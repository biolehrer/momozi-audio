"""Whisper-Prüfung als wiederverwendbares Modul (aus ki_pruefen.main herausgelöst)."""
import os, torch
import numpy as np
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput
import ki_pruefen as P

class ASR:
    def __init__(self, batch=16):
        torch.set_num_threads(os.cpu_count())
        self.batch = batch
        self.proc = WhisperProcessor.from_pretrained(P.MODEL)
        self.model = WhisperForConditionalGeneration.from_pretrained(P.MODEL, torch_dtype=torch.float32).eval()
        tok = self.tok = self.proc.tokenizer
        self.prefix = tok.convert_tokens_to_ids(['<|startoftranscript|>', '<|zh|>', '<|transcribe|>', '<|notimestamps|>'])
        self.eot = tok.convert_tokens_to_ids('<|endoftext|>')

    @torch.no_grad()
    def score(self, enc, texts):
        seqs = [self.prefix + self.tok(t, add_special_tokens=False).input_ids + [self.eot] for t in texts]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.eot, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.bool)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); mask[i, len(self.prefix):len(s)] = True
        logits = self.model(encoder_outputs=BaseModelOutput(last_hidden_state=enc), decoder_input_ids=ids[:, :-1]).logits
        lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return [float(x) for x in (lp * mask[:, 1:]).sum(-1)]

    @torch.no_grad()
    def evaluate(self, items, wavs, max_new=40):
        out = []
        for b in range(0, len(items), self.batch):
            its, xs = items[b:b + self.batch], wavs[b:b + self.batch]
            feats = self.proc.feature_extractor(xs, sampling_rate=16000, return_tensors='pt').input_features
            enc = self.model.model.encoder(feats).last_hidden_state
            gen = self.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=enc), language='zh', task='transcribe', max_new_tokens=max_new, num_beams=1, do_sample=False)
            texts = [t.strip() for t in self.tok.batch_decode(gen, skip_special_tokens=True)]
            le = self.score(enc, [it['s'] for it in its]); lf = self.score(enc, [t or ' ' for t in texts])
            for it, x, t, a, c in zip(its, xs, texts, le, lf):
                first = P.expected_syllables(it['n'])[0] if it['n'] else ''
                pv = P.prevoice_ms(x) if first.startswith(P.VOICELESS) else None
                out.append({**it, 'asr': t, 'cls': P.classify(it['s'], it['n'], t), 'ton': P.heard_tones(it['s'], it['n'], t),
                            'delta': round(c - a, 2), 'prevoice': pv})
        return out

def shorten(asr, seconds=8):
    """Encoder auf kurze Fenster begrenzen (wie audio_ctx bei whisper.cpp): Einzelwörter sind < 3 s, spart ~4/5 der Rechenzeit."""
    pos = int(seconds * 50)
    enc = asr.model.model.encoder
    enc.embed_positions.weight.data = enc.embed_positions.weight.data[:pos].clone()
    enc.embed_positions.num_embeddings = pos
    enc.config.max_source_positions = pos
    fe = asr.proc.feature_extractor
    fe.n_samples = seconds * 16000; fe.nb_max_frames = seconds * 100; fe.chunk_length = seconds


class SenseVoice:
    """Schnelle Zweitprüfung (SenseVoiceSmall int8 über sherpa-onnx, ~50 ms pro Wort auf CPU). Gleiche Auswertung wie Whisper."""
    def __init__(self, d=os.path.join(os.path.dirname(__file__), 'models', 'sv')):
        import sherpa_onnx
        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=f'{d}/model.int8.onnx', tokens=f'{d}/tokens.txt', language='zh', use_itn=False, num_threads=int(os.environ.get('SV_THREADS', os.cpu_count())))

    def evaluate(self, items, wavs):
        out = []
        for it, x in zip(items, wavs):
            s = self.rec.create_stream(); s.accept_waveform(16000, x); self.rec.decode_stream(s)
            t = s.result.text.strip()
            first = P.expected_syllables(it['n'])[0] if it['n'] else ''
            pv = P.prevoice_ms(x) if first.startswith(P.VOICELESS) else None
            out.append({**it, 'asr': t, 'cls': P.classify(it['s'], it['n'], t), 'ton': P.heard_tones(it['s'], it['n'], t), 'delta': 0.0, 'prevoice': pv})
        return out
