/* Pure-JS inference engine for the edge piano/orchestra separator.
 * No dependencies, no WebAssembly, no network. Mirrors MobileUMX.forward_core in
 * Python: int8 weights with per-output-channel scales, two BiLSTM layers, ratio
 * masking, chunked overlap-add synthesis.
 */
(function (global) {
  'use strict';

  // ---------------------------------------------------------------- decoding
  function b64bytes(s) {
    const bin = atob(s);
    const n = bin.length, out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const i8 = (s) => new Int8Array(b64bytes(s).buffer);
  const f32 = (s) => new Float32Array(b64bytes(s).buffer);
  const i32 = (s) => new Int32Array(b64bytes(s).buffer);
  // weights arrive either as int8 + per-row scale ("q"/"s") or as plain fp32 ("f")
  const ones = (k) => { const a = new Float32Array(k || 1); a.fill(1); return a; };
  // legacy int8 payloads pass a bare base64 string plus a separate scale string for LSTM
  // weights; the fp32 export passes {f, k}; fc layers are objects in both formats.
  const wdec = (d, sc) => typeof d === 'string'
      ? { q: i8(d), s: f32(sc) }
      : (d.f ? { q: f32(d.f), s: ones(d.k), k: d.k, n: d.n }
             : { q: i8(d.q), s: f32(d.s), k: d.k, n: d.n });

  // ---------------------------------------------------------------- FFT
  function FFT(n) {
    this.n = n;
    this.rev = new Uint32Array(n);
    const levels = Math.round(Math.log2(n));
    for (let i = 0; i < n; i++) {
      let x = i, r = 0;
      for (let j = 0; j < levels; j++) { r = (r << 1) | (x & 1); x >>= 1; }
      this.rev[i] = r;
    }
    const half = n >> 1;
    this.cos = new Float32Array(half);
    this.sin = new Float32Array(half);
    for (let i = 0; i < half; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / n);
      this.sin[i] = -Math.sin((2 * Math.PI * i) / n);
    }
  }
  FFT.prototype.transform = function (re, im) {
    const n = this.n, rev = this.rev, cos = this.cos, sin = this.sin;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1, step = n / len;
      for (let i = 0; i < n; i += len) {
        for (let j = 0; j < half; j++) {
          const k = j * step, c = cos[k], s = sin[k];
          const a = i + j, b = a + half;
          const xr = re[b] * c - im[b] * s;
          const xi = re[b] * s + im[b] * c;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
    }
  };

  function hann(n) {
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / n));
    return w;
  }

  // ---------------------------------------------------------------- STFT / iSTFT
  function stft(x, nfft, hop, win, fft) {
    const pad = nfft >> 1, n = x.length;
    const frames = 1 + Math.floor(n / hop), bins = (nfft >> 1) + 1;
    const re = new Float32Array(frames * bins), im = new Float32Array(frames * bins);
    const fr = new Float32Array(nfft), fi = new Float32Array(nfft);
    for (let t = 0; t < frames; t++) {
      for (let i = 0; i < nfft; i++) {
        const idx = t * hop - pad + i;
        let v;
        if (idx < 0) v = x[-idx]; else if (idx >= n) v = x[2 * (n - 1) - idx]; else v = x[idx];
        fr[i] = v * win[i]; fi[i] = 0;
      }
      fft.transform(fr, fi);
      const off = t * bins;
      for (let k = 0; k < bins; k++) { re[off + k] = fr[k]; im[off + k] = fi[k]; }
    }
    return { re, im, frames, bins };
  }

  function istft(re, im, frames, nfft, hop, win, fft, outLen) {
    const pad = nfft >> 1, bins = (nfft >> 1) + 1;
    const y = new Float32Array(outLen + 2 * pad), env = new Float32Array(outLen + 2 * pad);
    const fr = new Float32Array(nfft), fi = new Float32Array(nfft);
    for (let t = 0; t < frames; t++) {
      const off = t * bins;
      for (let k = 0; k < bins; k++) { fr[k] = re[off + k]; fi[k] = im[off + k]; }
      for (let k = bins; k < nfft; k++) { fr[k] = re[off + nfft - k]; fi[k] = -im[off + nfft - k]; }
      for (let k = 0; k < nfft; k++) fi[k] = -fi[k];       // inverse via conjugate
      fft.transform(fr, fi);
      const start = t * hop;
      for (let i = 0; i < nfft; i++) {
        y[start + i] += (fr[i] / nfft) * win[i];
        env[start + i] += win[i] * win[i];
      }
    }
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const e = env[i + pad];
      out[i] = e > 1e-10 ? y[i + pad] / e : 0;
    }
    return out;
  }

  // ---------------------------------------------------------------- network
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  class Net {
    constructor(d) {
      this.fc1 = wdec(d.fc1);
      this.fc1b = f32(d.fc1_b);
      this.fc2 = wdec(d.fc2);
      this.fc2b = f32(d.fc2_b);
      this.fc3 = wdec(d.fc3);
      this.lstm = d.lstm.map((l) => ({
        wih: wdec(l.wih, l.sih), whh: wdec(l.whh, l.shh),
        bih: f32(l.bih), bhh: f32(l.bhh),
      }));
      this.inMean = f32(d.input_mean);
      this.inScale = f32(d.input_scale);
      this.constKeep = f32(d.inband_const);
      this.constAll = f32(d.inband_const_relu);
      this.outBand = f32(d.outband_const);
      this.keepIdx = i32(d.keep_idx);
      this.kRows = d.k_rows;
      this.H = (d.hidden || 256) / 2;   // LSTM hidden per direction
      this.nLayers = this.lstm.length / 2;
    }

    /** mag: Float32Array ((c*maxBin+f)*frames+t). Returns (kRows*frames) post-ReLU. */
    forwardCore(mag, frames, report) {
      const maxBin = this.inMean.length, nin = 2 * maxBin;
      const K = this.fc1.k, H = this.H;

      const h1 = new Float32Array(frames * K);
      const x = new Float32Array(nin);
      for (let t = 0; t < frames; t++) {
        for (let c = 0; c < 2; c++) {
          const base = c * maxBin;
          for (let f = 0; f < maxBin; f++) {
            x[base + f] = (mag[(base + f) * frames + t] + this.inMean[f]) * this.inScale[f];
          }
        }
        const q = this.fc1.q, s = this.fc1.s, b = this.fc1b;
        for (let k = 0; k < K; k++) {
          const row = k * nin;
          let acc = 0;
          for (let n = 0; n < nin; n++) acc += q[row + n] * x[n];
          h1[t * K + k] = Math.tanh(acc * s[k] + b[k]);
        }
        if (report && (t & 31) === 0) report(0.55 * t / frames);
      }

      let seq = h1, inSize = K;
      const nLayers = this.nLayers;   // entries are [layer0 fwd, layer0 rev, ...]
      for (let L = 0; L < nLayers; L++) {
        const fwd = this.lstm[2 * L], rev = this.lstm[2 * L + 1];
        const gates = 4 * H;
        const preF = new Float32Array(frames * gates);
        const preR = new Float32Array(frames * gates);
        for (let t = 0; t < frames; t++) {
          const xo = t * inSize, go = t * gates;
          for (let g = 0; g < gates; g++) {
            const row = g * inSize;
            let a = 0, b = 0;
            const qf = fwd.wih.q, qr = rev.wih.q;
            for (let n = 0; n < inSize; n++) {
              const xv = seq[xo + n];
              a += qf[row + n] * xv;
              b += qr[row + n] * xv;
            }
            preF[go + g] = a * fwd.wih.s[g] + fwd.bih[g];
            preR[go + g] = b * rev.wih.s[g] + rev.bih[g];
          }
          if (report && (t & 63) === 0) report(0.55 + 0.18 * (L + t / frames) / nLayers);
        }
        const out = new Float32Array(frames * 2 * H);
        this._runDir(preF, fwd, frames, H, out, false);
        this._runDir(preR, rev, frames, H, out, true);
        seq = out; inSize = 2 * H;
      }

      const cat = new Float32Array(2 * K), h2 = new Float32Array(K);
      const mask = new Float32Array(frames * this.kRows);
      const q2 = this.fc2.q, s2 = this.fc2.s, b2 = this.fc2b;
      const q3 = this.fc3.q, s3 = this.fc3.s, b3 = this.constKeep;
      const raw3 = this.debug ? new Float32Array(frames * this.kRows) : null;
      const dbgH2 = this.debug ? new Float32Array(frames * K) : null;
      for (let t = 0; t < frames; t++) {
        for (let i = 0; i < K; i++) cat[i] = h1[t * K + i];
        for (let i = 0; i < 2 * H; i++) cat[K + i] = seq[t * 2 * H + i];
        for (let k = 0; k < K; k++) {
          const row = k * 2 * K;
          let acc = 0;
          for (let n = 0; n < 2 * K; n++) acc += q2[row + n] * cat[n];
          const v = acc * s2[k] + b2[k];
          h2[k] = v > 0 ? v : 0;
          if (dbgH2) dbgH2[t * K + k] = h2[k];
        }
        for (let j = 0; j < this.kRows; j++) {
          const row = j * K;
          let acc = 0;
          for (let n = 0; n < K; n++) acc += q3[row + n] * h2[n];
          if (raw3) raw3[t * this.kRows + j] = acc * s3[j];
          const v = acc * s3[j] + b3[this.keepIdx[j]];
          mask[t * this.kRows + j] = v > 0 ? v : 0;
        }
        if (report && (t & 31) === 0) report(0.73 + 0.27 * t / frames);
      }
      if (this.debug) this.dbg = { h1, lstm: seq, h2: dbgH2, raw3, mask };
      return mask;
    }

    _runDir(pre, par, frames, H, out, reverse) {
      const gates = 4 * H;
      const h = new Float32Array(H), c = new Float32Array(H), g = new Float32Array(gates);
      const q = par.whh.q, s = par.whh.s, bhh = par.bhh;
      const step = reverse ? -1 : 1;
      let t = reverse ? frames - 1 : 0;
      for (let n = 0; n < frames; n++, t += step) {
        const po = t * gates;
        for (let j = 0; j < gates; j++) {
          const row = j * H;
          let acc = 0;
          for (let k = 0; k < H; k++) acc += q[row + k] * h[k];
          g[j] = pre[po + j] + acc * s[j] + bhh[j];
        }
        for (let j = 0; j < H; j++) {
          const gi = sigmoid(g[j]), gf = sigmoid(g[H + j]);
          const gg = Math.tanh(g[2 * H + j]), go = sigmoid(g[3 * H + j]);
          c[j] = gf * c[j] + gi * gg;
          h[j] = go * Math.tanh(c[j]);
        }
        // PyTorch packs bidirectional output as [forward, backward] along the last axis
        const oo = (reverse ? H : 0) + t * 2 * H;
        for (let j = 0; j < H; j++) out[oo + j] = h[j];
      }
    }
  }

  // ---------------------------------------------------------------- separator
  class Separator {
    constructor(payload) {
      this.meta = payload.meta;
      this.nets = { piano: new Net(payload.targets.piano), orch: new Net(payload.targets.orch) };
      this.fft = new FFT(this.meta.n_fft);
      this.win = hann(this.meta.n_fft);
      // precompute, per target and channel, which kept rows belong to that channel
      this.scatter = {};
      for (const name of ['piano', 'orch']) {
        const net = this.nets[name], maxBin = net.inMean.length, K = net.kRows;
        const perCh = [[], []];
        for (let j = 0; j < K; j++) {
          const idx = net.keepIdx[j], c = (idx / maxBin) | 0;
          if (c < 2) perCh[c].push([j, idx - c * maxBin]);
        }
        this.scatter[name] = perCh;
      }
    }

    /** Async so the page can repaint between chunks; onProgress receives 0..1. */
    async process(mix, chunkSec, onProgress) {
      const { n_fft, hop, bins, max_bin, sr } = this.meta;
      const n = mix.left.length;
      const chunk = Math.floor(chunkSec * sr), step = chunk >> 1;
      const xwin = hann(chunk);
      const out = {
        pianoL: new Float32Array(n), pianoR: new Float32Array(n),
        orchL: new Float32Array(n), orchR: new Float32Array(n),
      };
      const norm = new Float32Array(n);
      const nChunks = 1 + Math.max(0, Math.ceil((n - chunk) / step));
      const totalSteps = nChunks * 4;
      let done = 0, pos = 0, ci = 0;
      const tick = () => new Promise((r) => setTimeout(r, 0));
      const report = async () => {
        if (onProgress) onProgress(Math.min(1, done / totalSteps));
        await tick();
      };

      while (true) {
        const end = Math.min(pos + chunk, n), len = end - pos;
        if (len < 32) break;
        const segL = new Float32Array(chunk), segR = new Float32Array(chunk);
        segL.set(mix.left.subarray(pos, end));
        segR.set(mix.right.subarray(pos, end));

        const S = [stft(segL, n_fft, hop, this.win, this.fft),
                   stft(segR, n_fft, hop, this.win, this.fft)];
        const frames = S[0].frames;

        // full magnitude, plus the in-band slice the network consumes
        const magF = [new Float32Array(frames * bins), new Float32Array(frames * bins)];
        const m = new Float32Array(2 * max_bin * frames);
        for (let c = 0; c < 2; c++) {
          const re = S[c].re, im = S[c].im, mf = magF[c];
          for (let i = 0; i < frames * bins; i++) mf[i] = Math.sqrt(re[i] * re[i] + im[i] * im[i]);
          for (let f = 0; f < max_bin; f++) {
            for (let t = 0; t < frames; t++) m[(c * max_bin + f) * frames + t] = mf[t * bins + f];
          }
        }
        done++; await report();

        // per-target magnitude estimate
        const estMag = {};
        for (const name of ['piano', 'orch']) {
          const net = this.nets[name];
          const core = net.forwardCore(m, frames, null);
          const K = net.kRows, perCh = this.scatter[name];
          for (let c = 0; c < 2; c++) {
            const mf = magF[c], base = c * max_bin;
            const row = new Float32Array(max_bin);
            const constC = net.constAll.subarray(base, base + max_bin);
            const out2 = new Float32Array(frames * bins);
            const list = perCh[c];
            for (let t = 0; t < frames; t++) {
              row.set(constC);
              const co = t * K;
              for (let q = 0; q < list.length; q++) row[list[q][1]] = core[co + list[q][0]];
              const o = t * bins;
              for (let f = 0; f < max_bin; f++) out2[o + f] = row[f] * mf[o + f];
              for (let f = max_bin; f < bins; f++) {
                const b = net.outBand[base + (f - max_bin)];
                out2[o + f] = (b > 0 ? b : 0) * mf[o + f];
              }
            }
            estMag[name + (c === 0 ? 'L' : 'R')] = out2;
          }
          done++; await report();
        }
        if (this.debug) this._lastEst = estMag;

        // ratio mask + inverse STFT
        const re = [], im = [];
        for (let c = 0; c < 2; c++) { re.push(new Float32Array(frames * bins)); im.push(new Float32Array(frames * bins)); }
        for (let c = 0; c < 2; c++) {
          const side = c === 0 ? 'L' : 'R';
          const Sp = S[c];
          for (const tgt of ['piano', 'orch']) {
            const a = estMag['piano' + side], b = estMag['orch' + side];
            const num = tgt === 'piano' ? a : b;
            for (let i = 0; i < frames * bins; i++) {
              const g = num[i] / (1e-10 + a[i] + b[i]);
              re[c][i] = Sp.re[i] * g; im[c][i] = Sp.im[i] * g;
            }
            const y = istft(re[c], im[c], frames, n_fft, hop, this.win, this.fft, chunk);
            const dst = out[tgt + side];
            for (let i = 0; i < len; i++) dst[pos + i] += y[i] * xwin[i];
          }
        }
        for (let i = 0; i < len; i++) norm[pos + i] += xwin[i];
        done++; await report();
        if (end >= n) break;
        pos += step; ci++;
      }

      for (let i = 0; i < n; i++) {
        const d = norm[i] > 1e-8 ? 1 / norm[i] : 0;
        out.pianoL[i] *= d; out.pianoR[i] *= d; out.orchL[i] *= d; out.orchR[i] *= d;
      }
      if (onProgress) onProgress(1);
      return out;
    }

    /* Greedy refinement ("separate the stems again").
     *
     * Round 1 is the ordinary separation. Every later round re-separates the
     * current piano and current orchestra, then adds the two children labelled
     * "piano" back into the piano stem and the two labelled "orchestra" back
     * into the orchestra stem:
     *
     *   round 2:  P1 -> PP + PO,  O1 -> OP + OO
     *             piano = PP + OP, orchestra = PO + OO
     *
     * Because each pass uses complementary ratio masks, piano + orchestra is
     * unchanged by refinement; the rows only re-assign energy between the two
     * outputs. Cost is 2*rounds - 1 full passes and errors from round 1 are
     * carried forward, so this is not an iterative solver and does not
     * guarantee a better estimate. */
    async processCascade(mix, chunkSec, rounds, onProgress, onRound) {
      rounds = Math.max(1, Math.floor(rounds || 1));
      const n = mix.left.length;
      const totalPasses = 2 * rounds - 1;
      let pass = 0;
      const run = async (left, right) => {
        const base = pass;
        const out = await this.process({ left, right }, chunkSec, (q) => {
          if (onProgress) onProgress(Math.min(1, (base + q) / totalPasses));
        });
        pass++;
        return out;
      };

      let first = await run(mix.left, mix.right);
      let P = { left: first.pianoL, right: first.pianoR };
      let O = { left: first.orchL, right: first.orchR };
      if (onRound) onRound({ round: 1, passes: 1, pianoL: P.left, pianoR: P.right, orchL: O.left, orchR: O.right });

      for (let r = 1; r < rounds; r++) {
        const a = await run(P.left, P.right);
        const b = await run(O.left, O.right);
        const pL = new Float32Array(n), pR = new Float32Array(n);
        const oL = new Float32Array(n), oR = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          pL[i] = a.pianoL[i] + b.pianoL[i];
          pR[i] = a.pianoR[i] + b.pianoR[i];
          oL[i] = a.orchL[i] + b.orchL[i];
          oR[i] = a.orchR[i] + b.orchR[i];
        }
        P = { left: pL, right: pR };
        O = { left: oL, right: oR };
        if (onRound) onRound({ round: r + 1, passes: 2 * (r + 1) - 1, pianoL: pL, pianoR: pR, orchL: oL, orchR: oR });
      }

      if (onProgress) onProgress(1);
      return {
        pianoL: P.left, pianoR: P.right, orchL: O.left, orchR: O.right,
        rounds, passes: totalPasses,
      };
    }
  }

  const api = { Separator, Net, FFT, stft, istft, hann };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  global.UMXEngine = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);

