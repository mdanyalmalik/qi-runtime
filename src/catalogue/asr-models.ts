// Speech recognition (speech to text) models. Each names its pipeline (how src/runtime/asr/asr-engine.ts turns 16 kHz
// audio into text) and its files. Our exports: tools/export/export_whisper.py and its siblings; each size's weights are
// quantized as far as its word error rate allows (tools/export/asr_eval.py, LibriSpeech, Whisper's normalizer).

import type { ModelLicense } from './image-models';
import { NOT_UPLOADED, OWN_EXPORTS, type ArtifactFile, type Precision } from './models';
import { DEV } from '../config/env';
import { findRegistered } from './registry';

/** One ONNX graph and the weight files beside it (named in the graph by their file names). */
export interface AsrGraph {
  graph: ArtifactFile;
  data?: ArtifactFile[];
}

/** How a model turns audio into text (src/runtime/asr/asr-engine.ts runs each kind). */
export type AsrPipeline =
  | {
      /**
       * Whisper (OpenAI): log-mel features of a 30 s window (80 bands, 128 from large-v3) → the encoder, which also
       * gives each decoder layer's cross-attention keys and values → the decoder writes text tokens greedily after
       * <|startoftranscript|><|language|><|transcribe|><|notimestamps|>. Exported by tools/export/export_whisper.py.
       */
      kind: 'whisper';
      mels: number;
      layers: number;
      heads: number;
      headDim: number;
      tokenizer: ArtifactFile;
      /** generation_config.json: language and task token ids, suppressed tokens. */
      generation: ArtifactFile;
      encoder: AsrGraph;
      decoder: AsrGraph;
    }
  | {
      /**
       * Moonshine Streaming (Moonshine AI): raw 16 kHz audio in 5 ms frames → the encoder (sliding-window attention),
       * which also gives each decoder layer's cross-attention keys and values → the decoder writes text tokens
       * greedily from <s> to </s>, at most 6.5 per second of audio. English. Exported by
       * tools/export/export_moonshine.py.
       */
      kind: 'moonshine';
      layers: number;
      heads: number;
      headDim: number;
      tokenizer: ArtifactFile;
      encoder: AsrGraph;
      decoder: AsrGraph;
    }
  | {
      /**
       * Parakeet TDT (NVIDIA): NeMo log-mel features → the FastConformer encoder (80 ms per frame, on the GPU) →
       * greedy token-and-duration transducer decoding over its frames with the small prediction (LSTM) and joint
       * networks (on the CPU: one tiny step per frame). The language is whatever is spoken (25 European
       * languages). Exported by tools/export/export_parakeet.py.
       */
      kind: 'parakeet';
      /** config.json: blank token id, durations, the prediction network's size. */
      config: ArtifactFile;
      tokenizer: ArtifactFile;
      encoder: AsrGraph;
      decoder: AsrGraph;
      joint: AsrGraph;
    }
  | {
      /**
       * Cohere Transcribe 2 (Cohere): NeMo log-mel features (as Parakeet's) of up to 35 s → the FastConformer encoder,
       * which also gives each decoder layer's cross-attention keys and values → the decoder (grouped-query attention,
       * its cache `kvHeads` wide) writes text tokens greedily after ▁<|startofcontext|><|startoftranscript|><|pnc|>
       * <|verbatim or clean|><|language or unklang|>. It doesn't write the language it detects. Exported by
       * tools/export/export_cohere_asr.py.
       */
      kind: 'cohere-asr';
      layers: number;
      /** The decoder's key and value heads (its cache's width). */
      heads: number;
      headDim: number;
      tokenizer: ArtifactFile;
      /** cohere.json: the prompt's token ids, the end token and the most tokens a window may have. */
      config: ArtifactFile;
      encoder: AsrGraph;
      decoder: AsrGraph;
    }
  | {
      /**
       * Qwen3-ASR (Qwen):Whisper's 128-band log-mel → the audio encoder (1 s chunks, 13 positions each) and projector →
       * those positions in place of <|audio_pad|> in a chat prompt → the Qwen3 language model (ONNX Runtime GenAI's
       * graph, from embeddings; float16 cache on the GPU) writes "language <Name><asr_text>" and the text, or only the
       * text when the language is given. Exported by tools/export/export_qwen3_asr.py.
       */
      kind: 'qwen3-asr';
      layers: number;
      kvHeads: number;
      headDim: number;
      hidden: number;
      tokenizer: ArtifactFile;
      audio: AsrGraph;
      embed: AsrGraph;
      lm: AsrGraph;
    };

export interface AsrModelSpec {
  id: string;
  name: string;
  publisher: string;
  parameters: string;
  /** Total parameters, for ordering by size. */
  parameterCount: number;
  summary: string;
  license: ModelLicense;
  source: { host: 'huggingface'; repo: string; revision: string };
  precision: Precision;
  /** The languages it transcribes ([code, name]); the first is the default when it can't detect the language. */
  languages: readonly (readonly [string, string])[];
  /** Whether it can tell which language is spoken (the language setting then offers "Detect"). */
  detectsLanguage: boolean;
  /** Whether a language can be chosen (the setting is shown); otherwise the model just transcribes what it hears. */
  chooseLanguage: boolean;
  pipeline: AsrPipeline;
  /** Only in development builds (not yet uploaded). */
  devOnly?: boolean;
  /** Can't run on ONNX Runtime's CPU engine (Qwen3-ASR: its attention node carries q/k norms only GPU backends run). */
  gpuOnly?: boolean;
}

/** Whisper's languages, as its tokenizer names them. */
export const WHISPER_LANGUAGES = [
  ['en', 'English'], ['zh', 'Chinese'], ['de', 'German'], ['es', 'Spanish'], ['ru', 'Russian'], ['ko', 'Korean'],
  ['fr', 'French'], ['ja', 'Japanese'], ['pt', 'Portuguese'], ['tr', 'Turkish'], ['pl', 'Polish'], ['ca', 'Catalan'],
  ['nl', 'Dutch'], ['ar', 'Arabic'], ['sv', 'Swedish'], ['it', 'Italian'], ['id', 'Indonesian'], ['hi', 'Hindi'],
  ['fi', 'Finnish'], ['vi', 'Vietnamese'], ['he', 'Hebrew'], ['uk', 'Ukrainian'], ['el', 'Greek'], ['ms', 'Malay'],
  ['cs', 'Czech'], ['ro', 'Romanian'], ['da', 'Danish'], ['hu', 'Hungarian'], ['ta', 'Tamil'], ['no', 'Norwegian'],
  ['th', 'Thai'], ['ur', 'Urdu'], ['hr', 'Croatian'], ['bg', 'Bulgarian'], ['lt', 'Lithuanian'], ['la', 'Latin'],
  ['mi', 'Maori'], ['ml', 'Malayalam'], ['cy', 'Welsh'], ['sk', 'Slovak'], ['te', 'Telugu'], ['fa', 'Persian'],
  ['lv', 'Latvian'], ['bn', 'Bengali'], ['sr', 'Serbian'], ['az', 'Azerbaijani'], ['sl', 'Slovenian'], ['kn', 'Kannada'],
  ['et', 'Estonian'], ['mk', 'Macedonian'], ['br', 'Breton'], ['eu', 'Basque'], ['is', 'Icelandic'], ['hy', 'Armenian'],
  ['ne', 'Nepali'], ['mn', 'Mongolian'], ['bs', 'Bosnian'], ['kk', 'Kazakh'], ['sq', 'Albanian'], ['sw', 'Swahili'],
  ['gl', 'Galician'], ['mr', 'Marathi'], ['pa', 'Punjabi'], ['si', 'Sinhala'], ['km', 'Khmer'], ['sn', 'Shona'],
  ['yo', 'Yoruba'], ['so', 'Somali'], ['af', 'Afrikaans'], ['oc', 'Occitan'], ['ka', 'Georgian'], ['be', 'Belarusian'],
  ['tg', 'Tajik'], ['sd', 'Sindhi'], ['gu', 'Gujarati'], ['am', 'Amharic'], ['yi', 'Yiddish'], ['lo', 'Lao'],
  ['uz', 'Uzbek'], ['fo', 'Faroese'], ['ht', 'Haitian Creole'], ['ps', 'Pashto'], ['tk', 'Turkmen'], ['nn', 'Nynorsk'],
  ['mt', 'Maltese'], ['sa', 'Sanskrit'], ['lb', 'Luxembourgish'], ['my', 'Myanmar'], ['bo', 'Tibetan'], ['tl', 'Tagalog'],
  ['mg', 'Malagasy'], ['as', 'Assamese'], ['tt', 'Tatar'], ['haw', 'Hawaiian'], ['ln', 'Lingala'], ['ha', 'Hausa'],
  ['ba', 'Bashkir'], ['jw', 'Javanese'], ['su', 'Sundanese'],
] as const;

/** Languages Qwen3-ASR can be told to transcribe in (its processor's list; it detects others itself). */
export const QWEN3_ASR_LANGUAGES = [
  ['ar', 'Arabic'], ['yue', 'Cantonese'], ['zh', 'Chinese'], ['cs', 'Czech'], ['da', 'Danish'], ['nl', 'Dutch'],
  ['en', 'English'], ['fil', 'Filipino'], ['fi', 'Finnish'], ['fr', 'French'], ['de', 'German'], ['el', 'Greek'],
  ['hi', 'Hindi'], ['hu', 'Hungarian'], ['id', 'Indonesian'], ['it', 'Italian'], ['ja', 'Japanese'], ['ko', 'Korean'],
  ['mk', 'Macedonian'], ['ms', 'Malay'], ['fa', 'Persian'], ['pl', 'Polish'], ['pt', 'Portuguese'], ['ro', 'Romanian'],
  ['ru', 'Russian'], ['es', 'Spanish'], ['sv', 'Swedish'], ['th', 'Thai'], ['tr', 'Turkish'], ['vi', 'Vietnamese'],
] as const;

const WHISPER_LICENSE: ModelLicense = { name: 'Apache 2.0', url: 'https://www.apache.org/licenses/LICENSE-2.0' };

const file = (path: string, sizeBytes: number, sha256: string): ArtifactFile => ({ path, sizeBytes, sha256 });

/** A Whisper size: the parts every size shares, filled in. */
function whisper(spec: {
  id: string;
  name: string;
  parameters: string;
  parameterCount: number;
  summary: string;
  repo: string;
  revision: string;
  license?: ModelLicense;
  precision: Precision;
  mels: number;
  layers: number;
  heads: number;
  generation: ArtifactFile;
  encoder: ArtifactFile;
  decoder: ArtifactFile;
  /** Large-v3's tokenizer (and turbo's) adds Cantonese. */
  tokenizer?: ArtifactFile;
  languages?: AsrModelSpec['languages'];
}): AsrModelSpec {
  return {
    id: spec.id,
    name: spec.name,
    publisher: 'OpenAI',
    parameters: spec.parameters,
    parameterCount: spec.parameterCount,
    summary: spec.summary,
    license: spec.license ?? WHISPER_LICENSE,
    source: { host: 'huggingface', repo: `${OWN_EXPORTS}/${spec.repo}`, revision: spec.revision },
    precision: spec.precision,
    languages: spec.languages ?? WHISPER_LANGUAGES,
    detectsLanguage: true,
    chooseLanguage: true,
    pipeline: {
      kind: 'whisper',
      mels: spec.mels,
      layers: spec.layers,
      heads: spec.heads,
      headDim: 64,
      tokenizer: spec.tokenizer ?? WHISPER_TOKENIZER,
      generation: spec.generation,
      encoder: { graph: spec.encoder },
      decoder: { graph: spec.decoder },
    },
    devOnly: spec.revision === NOT_UPLOADED,
  };
}

/** The same tokenizer for every size (written by export_whisper.py as a fast tokenizer). */
const WHISPER_TOKENIZER = file('tokenizer.json', 3930494, '7b469ff15eb7816315aa45eec391f5943d639b9d73d110f5c003df5192fd54e3');

const WHISPER_TINY = whisper({
  id: 'whisper-tiny',
  name: 'Whisper Tiny',
  parameters: '39M',
  parameterCount: 39_000_000,
  summary: 'OpenAI’s smallest Whisper: 99 languages, fast but the least accurate. A 56 MB download.',
  repo: 'Whisper-Tiny-ONNX-WebGPU',
  revision: '2a5aa5939ec481ca0b2c118861173fedc0f4e7ed',
  precision: 'q8',
  mels: 80,
  layers: 4,
  heads: 6,
  generation: file('generation_config.json', 3747, 'a5d5325911f16e74001a72fa13d6e208eee51548f994646de1f4b4cc8b35b512'),
  encoder: file('encoder.onnx', 12074523, 'f702c3b2d21a02c96ac84454ca4e47b1d60a61905a0f7e42729725dc1f7c2f98'),
  decoder: file('decoder.onnx', 44426251, 'bbc4b62bf086e36d6e8449152822cf5f2258a9198ba1b64096c2bb3862b7af80'),
});

const WHISPER_BASE = whisper({
  id: 'whisper-base',
  name: 'Whisper Base',
  parameters: '74M',
  parameterCount: 74_000_000,
  summary: 'OpenAI’s Whisper Base: 99 languages, still quick, clearly better than Tiny. A 191 MB download.',
  repo: 'Whisper-Base-ONNX-WebGPU',
  revision: 'db13b3d508409534490c9eaffd7b09f7366745c0',
  precision: 'q8',
  mels: 80,
  layers: 6,
  heads: 8,
  generation: file('generation_config.json', 3807, '444b3f636d2fff89dd9ecf549e2a085b61f7ff0fa0246d4628bac6a3b8cc9ba4'),
  encoder: file('encoder.onnx', 29124275, 'e9b741fda4541b59983fa55e49eca0e168ecd55f48d4ec8c384956bda20acd41'),
  decoder: file('decoder.onnx', 162093579, '3f3179d1952a027b2b82a6cf60f3633a3649dbba82eca2ae65c14391a89da701'),
});

const WHISPER_SMALL = whisper({
  id: 'whisper-small',
  name: 'Whisper Small',
  parameters: '244M',
  parameterCount: 244_000_000,
  summary: 'OpenAI’s Whisper Small: 99 languages, a good balance of speed and accuracy. A 185 MB download.',
  repo: 'Whisper-Small-ONNX-WebGPU',
  revision: '9e2fb9b6b5b3e5f26ebda3db339676f3442f3cdd',
  precision: 'q4',
  mels: 80,
  layers: 12,
  heads: 12,
  generation: file('generation_config.json', 3868, '71565b8ef50d0bf7a1193ed4bbed195b94e70c18894d81bba2f1233dcec3ab53'),
  encoder: file('encoder.onnx', 68424718, '671d5172d89f4c893e36c48fa9f32f1d9ec3d356a927caa759b4916a51a927c8'),
  decoder: file('decoder.onnx', 112748760, '87f85b875c66d61a3a2b3b0fb63a25762a5637596e5f6650e26a7605789383d2'),
});

const WHISPER_MEDIUM = whisper({
  id: 'whisper-medium',
  name: 'Whisper Medium',
  parameters: '769M',
  parameterCount: 769_000_000,
  summary: 'OpenAI’s Whisper Medium: 99 languages, accurate, slower than the smaller sizes. A 525 MB download.',
  repo: 'Whisper-Medium-ONNX-WebGPU',
  revision: '689f3d0999d3e3dd8d1262b575440a14adfdf809',
  precision: 'q4',
  mels: 80,
  layers: 24,
  heads: 16,
  generation: file('generation_config.json', 3755, '503290bc2da3923915d96a96ab96ddaa76e7ea18fbd4c5c1822a2947c82c86db'),
  encoder: file('encoder.onnx', 231795052, 'c905cc8dd8527c6208c00bf198126ee039ed735b1c32528160061e664de792d2'),
  decoder: file('decoder.onnx', 288886799, 'dbf3ab38e592e30dd9885abd6a247f283b0016623c0861547e2705076e15d138'),
});

/** Large-v3 and turbo: 128 mel bands and a tokenizer with Cantonese. */
const WHISPER_V3_TOKENIZER = file('tokenizer.json', 3930645, '5c1bf30c9e716e1477bedef846b01be0013daecb89e9e3ef7ab89b23c178df1b');
const WHISPER_V3_LANGUAGES = [...WHISPER_LANGUAGES, ['yue', 'Cantonese']] as const;

const WHISPER_LARGE_V3 = whisper({
  id: 'whisper-large-v3',
  name: 'Whisper Large v3',
  parameters: '1.55B',
  parameterCount: 1_550_000_000,
  summary: 'OpenAI’s most accurate Whisper: 100 languages, but slow and a 1 GB download. Turbo is nearly as accurate and much faster.',
  repo: 'Whisper-Large-v3-ONNX-WebGPU',
  revision: '250781d9f9557ebff7583e5e90b1f845d45aa479',
  precision: 'q4',
  mels: 128,
  layers: 32,
  heads: 20,
  tokenizer: WHISPER_V3_TOKENIZER,
  languages: WHISPER_V3_LANGUAGES,
  generation: file('generation_config.json', 3903, 'fbdfa70135de9b1d31553393f14e80aaeb1936ea36576b2ba864055943c09d23'),
  encoder: file('encoder.onnx', 475127935, '26e01b3f063e3811c273593930d2472700a3cc6b0810563a248672aa4b95a6b4'),
  decoder: file('decoder.onnx', 545328885, '2bd0610ed0f8c2164098fee9c1fc37551ff10fe97165b123f28a73a7974a3824'),
});

const WHISPER_TURBO = whisper({
  id: 'whisper-large-v3-turbo',
  name: 'Whisper Large v3 Turbo',
  parameters: '809M',
  parameterCount: 809_000_000,
  summary: 'Large v3 with a 4-layer decoder: about as accurate, much faster. 100 languages. A 560 MB download.',
  repo: 'Whisper-Large-v3-Turbo-ONNX-WebGPU',
  revision: 'cce045d095d65530d8100c1adb31c0040fd78a8a',
  license: { name: 'MIT', url: 'https://huggingface.co/openai/whisper-large-v3-turbo' },
  precision: 'q4',
  mels: 128,
  layers: 4,
  heads: 20,
  tokenizer: WHISPER_V3_TOKENIZER,
  languages: WHISPER_V3_LANGUAGES,
  generation: file('generation_config.json', 3772, 'cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c'),
  encoder: file('encoder.onnx', 417589099, 'c34e875b8e5207cd8cf4df279eaae271705035528942d61c583ea4a68bd0c4bd'),
  decoder: file('decoder.onnx', 141100299, '0cb7575e56a472a4ea79f1cf50fc3b8f618a90bc970f92737033c5f5f0f1f154'),
});

const MOONSHINE_TOKENIZER = file('tokenizer.json', 1676069, '28bbc54a47dfa33673affa26010f23ac452685b18c76e81451d9b3ea25a54d54');

/** A Moonshine Streaming size. */
function moonshine(spec: {
  size: 'Tiny' | 'Small' | 'Medium';
  parameters: string;
  parameterCount: number;
  summary: string;
  revision: string;
  layers: number;
  heads: number;
  headDim: number;
  encoder: ArtifactFile;
  decoder: ArtifactFile;
}): AsrModelSpec {
  return {
    id: `moonshine-streaming-${spec.size.toLowerCase()}`,
    name: `Moonshine ${spec.size}`,
    publisher: 'Moonshine AI',
    parameters: spec.parameters,
    parameterCount: spec.parameterCount,
    summary: spec.summary,
    license: { name: 'MIT', url: `https://huggingface.co/UsefulSensors/moonshine-streaming-${spec.size.toLowerCase()}` },
    source: { host: 'huggingface', repo: `${OWN_EXPORTS}/Moonshine-Streaming-${spec.size}-ONNX-WebGPU`, revision: spec.revision },
    precision: 'q8',
    languages: [['en', 'English']],
    detectsLanguage: false,
    chooseLanguage: false,
    pipeline: {
      kind: 'moonshine',
      layers: spec.layers,
      heads: spec.heads,
      headDim: spec.headDim,
      tokenizer: MOONSHINE_TOKENIZER,
      encoder: { graph: spec.encoder },
      decoder: { graph: spec.decoder },
    },
    devOnly: spec.revision === NOT_UPLOADED,
  };
}

const MOONSHINE_TINY = moonshine({
  size: 'Tiny',
  parameters: '34M',
  parameterCount: 34_000_000,
  summary: 'Moonshine AI’s smallest live-transcription model: English, very fast, made for speech as it happens. A 49 MB download.',
  revision: '9027162a003417b471211f70d6e480e097975496',
  layers: 6,
  heads: 8,
  headDim: 40,
  encoder: file('encoder.onnx', 17489960, 'c8dd11cc2dcc4c6be106d6eaaeca80a9532f98546dfcaffe9a6db5c516bf2194'),
  decoder: file('decoder.onnx', 31108055, '8aae29646328b7a03bc9e77ceda11ccd829e1a31390e5d87f159b415f0315a67'),
});

const MOONSHINE_SMALL = moonshine({
  size: 'Small',
  parameters: '123M',
  parameterCount: 123_000_000,
  summary: 'Moonshine AI’s live-transcription model, small: English, fast and accurate. A 160 MB download.',
  revision: '4cf05e7c838318583b626181a6ffa26f5683a803',
  layers: 10,
  heads: 8,
  headDim: 64,
  encoder: file('encoder.onnx', 75563188, 'fc68b507468fee501811fea81294389ad042e36d69762e443572452c079f761d'),
  decoder: file('decoder.onnx', 83078631, '4fe6150eb693499048c080dfb7085c8df6e70279a1754ae8c9210faef25317b8'),
});

const MOONSHINE_MEDIUM = moonshine({
  size: 'Medium',
  parameters: '245M',
  parameterCount: 245_000_000,
  summary: 'Moonshine AI’s largest live-transcription model: English, close to Whisper Medium’s accuracy at a fraction of the work. A 301 MB download.',
  revision: 'c8340faa86b18cbbd7c73fd7de10fb9f060b0735',
  layers: 14,
  heads: 10,
  headDim: 64,
  encoder: file('encoder.onnx', 145468567, '32d16b71b09f0be310fc607c2e39d3a0ed30bc4165f6992563ea21f6b079fa20'),
  decoder: file('decoder.onnx', 153813613, '4ff0a6643e7f74038d9b2eb023030288906de0d9ecf36e05e180a897abbca6ff'),
});

/** Parakeet TDT 0.6B v3's languages (it transcribes whichever is spoken). */
const PARAKEET_LANGUAGES = [
  ['bg', 'Bulgarian'], ['hr', 'Croatian'], ['cs', 'Czech'], ['da', 'Danish'], ['nl', 'Dutch'], ['en', 'English'], ['et', 'Estonian'],
  ['fi', 'Finnish'], ['fr', 'French'], ['de', 'German'], ['el', 'Greek'], ['hu', 'Hungarian'], ['it', 'Italian'], ['lv', 'Latvian'],
  ['lt', 'Lithuanian'], ['mt', 'Maltese'], ['pl', 'Polish'], ['pt', 'Portuguese'], ['ro', 'Romanian'], ['ru', 'Russian'], ['sk', 'Slovak'],
  ['sl', 'Slovenian'], ['es', 'Spanish'], ['sv', 'Swedish'], ['uk', 'Ukrainian'],
] as const;

const PARAKEET_TDT_V3: AsrModelSpec = {
  id: 'parakeet-tdt-0.6b-v3',
  name: 'Parakeet TDT 0.6B v3',
  publisher: 'NVIDIA',
  parameters: '0.6B',
  parameterCount: 600_000_000,
  summary: 'NVIDIA’s Parakeet: very accurate and very fast in 25 European languages, which it tells apart by itself. A 492 MB download.',
  license: {
    name: 'CC BY 4.0',
    url: 'https://creativecommons.org/licenses/by/4.0/',
    notice: 'Parakeet TDT 0.6B v3 by NVIDIA, licensed under CC BY 4.0; converted and quantized for the browser.',
  },
  source: { host: 'huggingface', repo: `${OWN_EXPORTS}/Parakeet-TDT-0.6B-v3-ONNX-WebGPU`, revision: 'f79bb879d8f7dc0b60bab3682fe35d4ae7a90509' },
  precision: 'q4',
  languages: PARAKEET_LANGUAGES,
  detectsLanguage: false,
  chooseLanguage: false,
  pipeline: {
    kind: 'parakeet',
    config: file('config.json', 1153, 'e747b85e1bdfd300c8b8ac63bac8dd5221f8fe9bc275b48d06c735fcd6971b6e'),
    tokenizer: file('tokenizer.json', 1159960, 'bd321b096832a3f270bd3b2a88823957920f1a5c5ada71114a26ea729d0cbe91'),
    encoder: { graph: file('encoder.onnx', 421048597, 'a7ffd0a4900709fa378b4ff5b6b7df3470f51fadd01ad873f8a50ede6eebf672') },
    decoder: { graph: file('decoder.onnx', 48874219, '0c632dd252f43917a04aa80c58af90722d332a0114ffce7f63243a3069d6a879') },
    joint: { graph: file('joint.onnx', 21020120, '3f93b6bd690a8dbf8c9c2a4a3c9fef39172f81d7394c836c796d21e6def1b9be') },
  },
};
PARAKEET_TDT_V3.devOnly = PARAKEET_TDT_V3.source.revision === NOT_UPLOADED;

/** Cohere Transcribe 2's languages (it detects which of them is spoken when none is given). */
const COHERE_LANGUAGES = [
  ['en', 'English'], ['ar', 'Arabic'], ['zh', 'Chinese'], ['nl', 'Dutch'], ['fr', 'French'], ['de', 'German'], ['el', 'Greek'],
  ['it', 'Italian'], ['ja', 'Japanese'], ['ko', 'Korean'], ['pl', 'Polish'], ['pt', 'Portuguese'], ['es', 'Spanish'], ['vi', 'Vietnamese'],
] as const;

/** A Cohere Transcribe 2 size. */
function cohereTranscribe(spec: {
  id: string;
  name: string;
  parameters: string;
  parameterCount: number;
  summary: string;
  source: string;
  repo: string;
  revision: string;
  precision: Precision;
  layers: number;
  heads: number;
  config: ArtifactFile;
  tokenizer: ArtifactFile;
  encoder: ArtifactFile;
  /** The encoder's weights, when they're over 2 GB as one graph would be. */
  encoderData?: ArtifactFile;
  decoder: ArtifactFile;
}): AsrModelSpec {
  return {
    id: spec.id,
    name: spec.name,
    publisher: 'Cohere',
    parameters: spec.parameters,
    parameterCount: spec.parameterCount,
    summary: spec.summary,
    license: { name: 'Apache 2.0', url: `https://huggingface.co/${spec.source}` },
    source: { host: 'huggingface', repo: `${OWN_EXPORTS}/${spec.repo}`, revision: spec.revision },
    precision: spec.precision,
    languages: COHERE_LANGUAGES,
    detectsLanguage: true,
    chooseLanguage: true,
    pipeline: {
      kind: 'cohere-asr',
      layers: spec.layers,
      heads: spec.heads,
      headDim: 128,
      tokenizer: spec.tokenizer,
      config: spec.config,
      encoder: spec.encoderData ? { graph: spec.encoder, data: [spec.encoderData] } : { graph: spec.encoder },
      decoder: { graph: spec.decoder },
    },
    devOnly: spec.revision === NOT_UPLOADED,
  };
}

const COHERE_CONFIG = file('cohere.json', 375, '8c036a059a855e98ed15d75e2cb831cc51dbbd6dc0b95531ffc52c7d70a25128');
const COHERE_TOKENIZER = file('tokenizer.json', 1816684, 'e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5');

const COHERE_TRANSCRIBE_2 = cohereTranscribe({
  id: 'cohere-transcribe-2',
  name: 'Cohere Transcribe 2',
  parameters: '2B',
  parameterCount: 2_000_000_000,
  summary: 'Cohere’s most accurate speech recognition model, among the best open models: 14 languages, which it can detect itself, as spoken or cleaned up. A 1.47 GB download.',
  source: 'CohereLabs/cohere-transcribe-2.0',
  repo: 'Cohere-Transcribe-2-ONNX-WebGPU',
  revision: '7a19d44abc48dff23bbb90e75f784c6ca5c517ab',
  precision: 'q4',
  layers: 8,
  heads: 4,
  config: COHERE_CONFIG,
  tokenizer: COHERE_TOKENIZER,
  encoder: file('encoder.onnx', 2834109, '0f8c51c233ac0b3f3c1e3e5aa896182a8311e36795387946108205241c6f559e'),
  encoderData: file('encoder.onnx.data', 1367790848, 'ed972050cf6f39b894b78797d7bfdeb535412bbec22df2917da0440e67d034f2'),
  decoder: file('decoder.onnx', 94760310, '56c6aa5fa894d631e2e55cf26ced6b38386fa6f00cacd54281635af4c5b7f0c5'),
});

const COHERE_TRANSCRIBE_2_NANO = cohereTranscribe({
  id: 'cohere-transcribe-2-nano',
  name: 'Cohere Transcribe 2 Nano',
  parameters: '450M',
  parameterCount: 450_000_000,
  summary: 'Cohere’s small speech recognition model: very accurate in 14 languages, which it can detect itself, as spoken or cleaned up. A 473 MB download.',
  source: 'CohereLabs/cohere-transcribe-2.0-nano',
  repo: 'Cohere-Transcribe-2-Nano-ONNX-WebGPU',
  revision: '42705b9fbaa9a4084e9117528d657d5626a42f3f',
  precision: 'q8',
  layers: 4,
  heads: 4,
  config: COHERE_CONFIG,
  tokenizer: COHERE_TOKENIZER,
  encoder: file('encoder.onnx', 415472211, 'b716a021a6bd9f644d007719ee63fced7e7a11519afbf8270dbd18537461a649'),
  decoder: file('decoder.onnx', 57870697, '5591f17c33c741bec818754305bff8fe9d134f53fc1d6c8e54ab1a454ee34a94'),
});

const QWEN_TOKENIZER = file('tokenizer.json', 11429653, 'fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05');

/** A Qwen3-ASR size. */
function qwen3Asr(spec: {
  size: '0.6B' | '1.7B';
  parameterCount: number;
  summary: string;
  revision: string;
  hidden: number;
  audio: ArtifactFile;
  embed: ArtifactFile;
  lm: ArtifactFile;
  lmData: ArtifactFile;
}): AsrModelSpec {
  return {
    id: `qwen3-asr-${spec.size.toLowerCase()}`,
    name: `Qwen3-ASR ${spec.size}`,
    publisher: 'Qwen',
    parameters: spec.size,
    parameterCount: spec.parameterCount,
    summary: spec.summary,
    license: { name: 'Apache 2.0', url: 'https://www.apache.org/licenses/LICENSE-2.0' },
    source: { host: 'huggingface', repo: `${OWN_EXPORTS}/Qwen3-ASR-${spec.size}-ONNX-WebGPU`, revision: spec.revision },
    precision: 'q4f16',
    languages: QWEN3_ASR_LANGUAGES,
    detectsLanguage: true,
    chooseLanguage: true,
    pipeline: {
      kind: 'qwen3-asr',
      layers: 28,
      kvHeads: 8,
      headDim: 128,
      hidden: spec.hidden,
      tokenizer: QWEN_TOKENIZER,
      audio: { graph: spec.audio },
      embed: { graph: spec.embed },
      lm: { graph: spec.lm, data: [spec.lmData] },
    },
    devOnly: spec.revision === NOT_UPLOADED,
    gpuOnly: true,
  };
}

const QWEN3_ASR_06B = qwen3Asr({
  size: '0.6B',
  parameterCount: 900_000_000,
  summary: 'Qwen’s speech recognition: 52 languages and dialects, accurate, detects the language itself. A 680 MB download.',
  revision: 'c2726734e3517767a0764d7e89703fe24a8f039c',
  hidden: 1024,
  audio: file('audio.onnx', 210584567, 'bd17d5724c471441d91f528719a6618166aba6c49595bd838cdccb48a29ceef5'),
  embed: file('embed.onnx', 97239424, '4384ee8168256998ca51840ea3e3e5eac4956c6215367775c4450a1187883590'),
  lm: file('lm/model.onnx', 276541, '966c1bc12d899713a4b631be88e1db98a34205f028bdd6aff52b31524e4a4085'),
  lmData: file('lm/model.onnx.data', 361562112, '1c7243e888d2f833eaaedb77f63ae7c034af68f728fd0e93bff589b63e9d1eac'),
});

const QWEN3_ASR_17B = qwen3Asr({
  size: '1.7B',
  parameterCount: 2_000_000_000,
  summary: 'Qwen’s larger speech recognition model: among the most accurate open models, 52 languages and dialects. A 1.55 GB download.',
  revision: 'f7ece79fec3493330534cb818f43fbff4b9deb24',
  hidden: 2048,
  audio: file('audio.onnx', 358472852, '3f06ab467157e34bc9cbb3ff04ef4cbbaab6325781fbf560ddaa48f474521c00'),
  embed: file('embed.onnx', 194478464, '2dade2517c417af4d58f3f20e85983dc7fe362e5f5c2d8eca3123507802a0709'),
  lm: file('lm/model.onnx', 242742, '2a974ffdd45b599a3934702dfd41cb46db16ed5af04df5eeb02af9dd4059432d'),
  lmData: file('lm/model.onnx.data', 984809472, '4515bfb2e853b12dedfba4dc887f31111a791e656b272478397af0f531260288'),
});

export const ALL_ASR_MODELS: readonly AsrModelSpec[] = [COHERE_TRANSCRIBE_2, COHERE_TRANSCRIBE_2_NANO, QWEN3_ASR_06B, QWEN3_ASR_17B, PARAKEET_TDT_V3, MOONSHINE_TINY, MOONSHINE_SMALL, MOONSHINE_MEDIUM, WHISPER_TINY, WHISPER_BASE, WHISPER_SMALL, WHISPER_MEDIUM, WHISPER_LARGE_V3, WHISPER_TURBO];

export const ASR_MODELS: readonly AsrModelSpec[] = ALL_ASR_MODELS.filter((m) => !m.devOnly || DEV);

export function findAsrModel(id: string): AsrModelSpec | undefined {
  return ASR_MODELS.find((m) => m.id === id) ?? findRegistered('transcribe', id);
}

/** Every file of a model, smallest first. */
export function asrModelFiles(model: AsrModelSpec): ArtifactFile[] {
  const files: ArtifactFile[] = [];
  const walk = (value: unknown) => {
    if (!value || typeof value !== 'object') return;
    if ('sha256' in value && 'path' in value) files.push(value as ArtifactFile);
    else for (const v of Object.values(value)) walk(v);
  };
  walk(model.pipeline);
  return [...new Set(files)].sort((a, b) => a.sizeBytes - b.sizeBytes);
}

export function asrModelBytes(model: AsrModelSpec): number {
  return asrModelFiles(model).reduce((n, f) => n + f.sizeBytes, 0);
}

/** Every graph of a model's pipeline, by role. */
export function asrGraphs(pipeline: AsrPipeline): Record<string, AsrGraph> {
  const out: Record<string, AsrGraph> = {};
  for (const [role, value] of Object.entries(pipeline)) {
    if (typeof value === 'object' && value !== null && 'graph' in value) out[role] = value as AsrGraph;
  }
  return out;
}
