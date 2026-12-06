//! DeepFilterNet3-LL networks on ONNX Runtime (CPU): the encoder and the two decoders as
//! separate graphs whose recurrent state is carried between hops. The streaming around
//! them lives in [`dfn_stream`](super::dfn_stream).

use std::collections::HashMap;

use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::{Outlet, Tensor, TensorElementType};

use crate::backend::build_ort_session;
use crate::backend::dfn_stream::{
    DF_ORDER, DfnNetwork, DfnStream, NB_DF, NB_ERB, StageDecision, apply_stages,
};
use crate::engine::{Backend, BackendFactory};

const MAX_GRAPH_INPUTS: usize = 9;
const MODEL_INT8: &str = "DeepFilterNet3-LL int8";

const ENC_INPUTS: &[(&str, &[usize])] = &[
    ("feat_erb", &[1, 1, 1, NB_ERB]),
    ("feat_spec", &[1, 2, 1, NB_DF]),
];
const ERB_INPUTS: &[(&str, &[usize])] = &[
    ("emb", &[1, 1, 512]),
    ("e3", &[1, 64, 1, 8]),
    ("e2", &[1, 64, 1, 8]),
    ("e1", &[1, 64, 1, 16]),
    ("e0", &[1, 64, 1, NB_ERB]),
];
const DF_INPUTS: &[(&str, &[usize])] = &[("emb", &[1, 1, 512]), ("c0", &[1, 64, 1, NB_DF])];
const ENC_OUTPUTS: &[(&str, &[usize])] = &[
    ("e0", &[1, 64, 1, NB_ERB]),
    ("e1", &[1, 64, 1, 16]),
    ("e2", &[1, 64, 1, 8]),
    ("e3", &[1, 64, 1, 8]),
    ("emb", &[1, 1, 512]),
    ("c0", &[1, 64, 1, NB_DF]),
    ("lsnr", &[1, 1, 1]),
];
const ERB_OUTPUTS: &[(&str, &[usize])] = &[("m", &[1, 1, 1, NB_ERB])];
const DF_OUTPUTS: &[(&str, &[usize])] = &[("coefs", &[1, 1, NB_DF, DF_ORDER * 2])];

#[derive(Clone, Copy)]
enum GraphKind {
    Encoder,
    ErbDecoder,
    DfDecoder,
}

impl GraphKind {
    fn name(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::ErbDecoder => "ERB decoder",
            Self::DfDecoder => "DF decoder",
        }
    }

    fn inputs(self) -> &'static [(&'static str, &'static [usize])] {
        match self {
            Self::Encoder => ENC_INPUTS,
            Self::ErbDecoder => ERB_INPUTS,
            Self::DfDecoder => DF_INPUTS,
        }
    }

    fn outputs(self) -> &'static [(&'static str, &'static [usize])] {
        match self {
            Self::Encoder => ENC_OUTPUTS,
            Self::ErbDecoder => ERB_OUTPUTS,
            Self::DfDecoder => DF_OUTPUTS,
        }
    }

    fn state_count(self) -> usize {
        match self {
            Self::Encoder => 7,
            Self::ErbDecoder | Self::DfDecoder => 4,
        }
    }
}

struct StatePair {
    input_index: usize,
    output_name: String,
    shape: Vec<usize>,
}

struct GraphSession {
    session: Session,
    inputs: Vec<Tensor<f32>>,
    input_names: Vec<String>,
    state_pairs: Vec<StatePair>,
    name: String,
    kind: GraphKind,
}

impl GraphSession {
    fn new(kind: GraphKind, model: &str, bytes: &[u8]) -> Result<Self, String> {
        let name = format!("{model} {}", kind.name());
        let session = build_ort_session(&name, bytes)?;
        let mut input_names = Vec::with_capacity(session.inputs().len());
        let mut input_shapes = Vec::with_capacity(session.inputs().len());
        for outlet in session.inputs() {
            let outlet_name = outlet.name().to_owned();
            if input_names.iter().any(|existing| existing == &outlet_name) {
                return Err(format!("{name} has duplicate input {outlet_name}"));
            }
            input_names.push(outlet_name);
            input_shapes.push(static_f32_shape(outlet, &name, "input")?);
        }
        if input_names.is_empty() || input_names.len() > MAX_GRAPH_INPUTS {
            return Err(format!(
                "{name} has {} inputs; expected 1..={MAX_GRAPH_INPUTS}",
                input_names.len()
            ));
        }

        let mut output_shapes = HashMap::with_capacity(session.outputs().len());
        for outlet in session.outputs() {
            let outlet_name = outlet.name().to_owned();
            let shape = static_f32_shape(outlet, &name, "output")?;
            if output_shapes.insert(outlet_name.clone(), shape).is_some() {
                return Err(format!("{name} has duplicate output {outlet_name}"));
            }
        }

        let mut ordinary_input_count = 0;
        let mut state_pairs = Vec::with_capacity(kind.state_count());
        for (input_index, (input_name, shape)) in input_names.iter().zip(&input_shapes).enumerate()
        {
            let Some(state_name) = input_name.strip_suffix("_in") else {
                ordinary_input_count += 1;
                let Some((_, expected_shape)) =
                    kind.inputs().iter().find(|(name, _)| name == input_name)
                else {
                    return Err(format!(
                        "{name} has unexpected non-state input {input_name}"
                    ));
                };
                if shape != *expected_shape {
                    return Err(format!(
                        "{name} input {input_name} has shape {shape:?}, expected {expected_shape:?}"
                    ));
                }
                continue;
            };

            let output_name = format!("{state_name}_out");
            let Some(output_shape) = output_shapes.get(&output_name) else {
                return Err(format!(
                    "{name} state input {input_name} has no {output_name}"
                ));
            };
            if shape != output_shape {
                return Err(format!(
                    "{name} state pair {input_name}/{output_name} has shapes {shape:?} and {output_shape:?}"
                ));
            }
            state_pairs.push(StatePair {
                input_index,
                output_name,
                shape: shape.clone(),
            });
        }
        if ordinary_input_count != kind.inputs().len() {
            return Err(format!(
                "{name} has {ordinary_input_count} ordinary inputs; expected {}",
                kind.inputs().len()
            ));
        }
        if state_pairs.len() != kind.state_count() {
            return Err(format!(
                "{name} has {} state pairs; expected {}",
                state_pairs.len(),
                kind.state_count()
            ));
        }
        for (output_name, expected_shape) in kind.outputs() {
            let Some(shape) = output_shapes.get(*output_name) else {
                return Err(format!("{name} is missing output {output_name}"));
            };
            if shape != *expected_shape {
                return Err(format!(
                    "{name} output {output_name} has shape {shape:?}, expected {expected_shape:?}"
                ));
            }
        }
        for output_name in output_shapes.keys() {
            if output_name.ends_with("_out") {
                if !state_pairs
                    .iter()
                    .any(|pair| pair.output_name == *output_name)
                {
                    return Err(format!("{name} has unpaired state output {output_name}"));
                }
            } else if !kind
                .outputs()
                .iter()
                .any(|(expected, _)| expected == output_name)
                && !(matches!(kind, GraphKind::DfDecoder) && output_name == "302")
            {
                return Err(format!("{name} has unexpected output {output_name}"));
            }
        }

        let inputs = input_shapes
            .iter()
            .map(|shape| tensor(shape, &name))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            session,
            inputs,
            input_names,
            state_pairs,
            name,
            kind,
        })
    }

    fn copy_input(&mut self, input_name: &str, values: &[f32]) -> Result<(), String> {
        let index = self
            .input_names
            .iter()
            .position(|name| name == input_name)
            .ok_or_else(|| format!("{} is missing input {input_name}", self.name))?;
        let input_len = self
            .inputs
            .get(index)
            .ok_or_else(|| format!("{} lost input index for {input_name}", self.name))?
            .extract_tensor()
            .1
            .len();
        if input_len != values.len() {
            return Err(format!(
                "{} input {input_name} has {} values, received {}",
                self.name,
                input_len,
                values.len()
            ));
        }
        let input = self
            .inputs
            .get_mut(index)
            .ok_or_else(|| format!("{} lost input index for {input_name}", self.name))?
            .extract_tensor_mut()
            .1;
        input.copy_from_slice(values);
        Ok(())
    }

    fn copy_output_to_input(
        &mut self,
        input_name: &str,
        outputs: &SessionOutputs<'_>,
        output_name: &str,
        shape: &[usize],
    ) -> Result<(), String> {
        let values = output_data(outputs, &self.name, output_name, shape)?;
        self.copy_input(input_name, values)
    }

    fn run(&mut self) -> Result<SessionOutputs<'_>, String> {
        let input_count = self.inputs.len();
        let input_values: [SessionInputValue<'_>; MAX_GRAPH_INPUTS] =
            std::array::from_fn(|index| {
                self.inputs[index.min(input_count - 1)].upcast_ref().into()
            });
        let outputs = self
            .session
            .run(&input_values[..input_count])
            .map_err(|error| format!("{} inference failed: {error}", self.name))?;
        drop(input_values);

        for pair in &self.state_pairs {
            let values = output_data(&outputs, &self.name, &pair.output_name, &pair.shape)?;
            let Some(input) = self.inputs.get_mut(pair.input_index) else {
                return Err(format!("{} lost state input index", self.name));
            };
            let target = input.extract_tensor_mut().1;
            if target.len() != values.len() {
                return Err(format!(
                    "{} state {} size changed",
                    self.name, pair.output_name
                ));
            }
            target.copy_from_slice(values);
        }
        Ok(outputs)
    }

    fn reset(&mut self) {
        for input in &mut self.inputs {
            input.extract_tensor_mut().1.fill(0.0);
        }
    }
}

/// The DFN3-LL graphs on ONNX Runtime (CPU).
///
/// State policy: the encoder advances every hop; a decoder the decision skips is not run,
/// so its recurrent state stays frozen. Errors: any failed run returns `Err` and leaves
/// the graphs' state undefined until `reset`. `reset` zeroes every graph's inputs and
/// state and cannot fail.
struct OrtNetwork {
    encoder: GraphSession,
    erb_decoder: GraphSession,
    df_decoder: GraphSession,
}

impl DfnNetwork for OrtNetwork {
    fn infer(
        &mut self,
        feat_erb: &[f32],
        feat_spec: &[f32],
        thresholds: [f32; 3],
        mask: &mut [f32],
        coefs: &mut [f32],
    ) -> Result<(f32, StageDecision), String> {
        self.encoder.copy_input("feat_erb", feat_erb)?;
        self.encoder.copy_input("feat_spec", feat_spec)?;
        let encoder_name = self.encoder.kind.name();
        let enc_outputs = self.encoder.run()?;
        let lsnr_values = output_data(&enc_outputs, encoder_name, "lsnr", &[1, 1, 1])?;
        let Some(&lsnr) = lsnr_values.first() else {
            return Err("DeepFilterNet encoder returned an empty lsnr".to_owned());
        };
        let stages = apply_stages(lsnr, thresholds[0], thresholds[1], thresholds[2]);

        if stages.apply_gains {
            for (name, shape) in [
                ("emb", &[1, 1, 512][..]),
                ("e3", &[1, 64, 1, 8][..]),
                ("e2", &[1, 64, 1, 8][..]),
                ("e1", &[1, 64, 1, 16][..]),
                ("e0", &[1, 64, 1, NB_ERB][..]),
            ] {
                self.erb_decoder
                    .copy_output_to_input(name, &enc_outputs, name, shape)?;
            }
            let erb_name = self.erb_decoder.kind.name();
            let erb_outputs = self.erb_decoder.run()?;
            mask.copy_from_slice(output_data(&erb_outputs, erb_name, "m", &[1, 1, 1, NB_ERB])?);
        }
        if stages.apply_df {
            for (name, shape) in [("emb", &[1, 1, 512][..]), ("c0", &[1, 64, 1, NB_DF][..])] {
                self.df_decoder
                    .copy_output_to_input(name, &enc_outputs, name, shape)?;
            }
            let df_name = self.df_decoder.kind.name();
            let df_outputs = self.df_decoder.run()?;
            coefs.copy_from_slice(output_data(
                &df_outputs,
                df_name,
                "coefs",
                &[1, 1, NB_DF, DF_ORDER * 2],
            )?);
        }
        Ok((lsnr, stages))
    }

    fn reset(&mut self) -> Result<(), String> {
        self.encoder.reset();
        self.erb_decoder.reset();
        self.df_decoder.reset();
        Ok(())
    }
}

/// The int8 graphs on ONNX Runtime (CPU).
pub fn int8() -> Result<DfnStream, String> {
    from_graph_bytes(
        include_bytes!("../../models/dfn3_ll_int8_enc.onnx"),
        include_bytes!("../../models/dfn3_ll_int8_erb_dec.onnx"),
        include_bytes!("../../models/dfn3_ll_int8_df_dec.onnx"),
        MODEL_INT8,
    )
}

pub fn int8_factory() -> BackendFactory {
    Box::new(|| Ok(Box::new(int8()?) as Box<dyn Backend>))
}

/// A stream over arbitrary encoder/ERB-decoder/DF-decoder graphs (the tests use the fp32 ones).
pub(crate) fn from_graph_bytes(
    encoder: &[u8],
    erb_decoder: &[u8],
    df_decoder: &[u8],
    model: &str,
) -> Result<DfnStream, String> {
    let net = OrtNetwork {
        encoder: GraphSession::new(GraphKind::Encoder, model, encoder)?,
        erb_decoder: GraphSession::new(GraphKind::ErbDecoder, model, erb_decoder)?,
        df_decoder: GraphSession::new(GraphKind::DfDecoder, model, df_decoder)?,
    };
    Ok(DfnStream::new(Box::new(net)))
}

fn tensor(shape: &[usize], name: &str) -> Result<Tensor<f32>, String> {
    let size = shape
        .iter()
        .try_fold(1usize, |size, dimension| size.checked_mul(*dimension))
        .ok_or_else(|| format!("{name} tensor size overflows usize"))?;
    Tensor::from_array((shape.to_vec(), vec![0.0f32; size]))
        .map_err(|error| format!("could not allocate {name} input tensor: {error}"))
}

fn static_f32_shape(outlet: &Outlet, name: &str, direction: &str) -> Result<Vec<usize>, String> {
    if outlet.dtype().tensor_type() != Some(TensorElementType::Float32) {
        return Err(format!(
            "{name} {direction} {} must be a float32 tensor",
            outlet.name()
        ));
    }
    let shape = outlet.dtype().tensor_shape().ok_or_else(|| {
        format!(
            "{name} {direction} {} must have a static tensor shape",
            outlet.name()
        )
    })?;
    if shape.is_empty() {
        return Err(format!(
            "{name} {direction} {} has an empty tensor shape",
            outlet.name()
        ));
    }
    shape
        .iter()
        .map(|dimension| {
            usize::try_from(*dimension)
                .ok()
                .filter(|dimension| *dimension > 0)
                .ok_or_else(|| {
                    format!(
                        "{name} {direction} {} has invalid shape {shape:?}",
                        outlet.name()
                    )
                })
        })
        .collect()
}

fn output_data<'a>(
    outputs: &'a SessionOutputs<'_>,
    model: &str,
    output_name: &str,
    expected_shape: &[usize],
) -> Result<&'a [f32], String> {
    let output = outputs
        .get(output_name)
        .ok_or_else(|| format!("{model} is missing output {output_name}"))?;
    let (shape, values) = output
        .try_extract_tensor::<f32>()
        .map_err(|error| format!("{model} output {output_name} is invalid: {error}"))?;
    if shape.len() != expected_shape.len()
        || shape
            .iter()
            .zip(expected_shape)
            .any(|(actual, expected)| *actual != *expected as i64)
    {
        return Err(format!(
            "{model} output {output_name} has runtime shape {shape:?}, expected {expected_shape:?}"
        ));
    }
    let expected_len = expected_shape.iter().product::<usize>();
    if values.len() != expected_len {
        return Err(format!(
            "{model} output {output_name} has {} values, expected {expected_len}",
            values.len()
        ));
    }
    Ok(values)
}
