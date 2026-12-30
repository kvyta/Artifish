/* Fish in the browser: a JavaScript port of fish/engine.py, tracker.py, bots.py,
 * encode.py, the per-card network (model.py, inference only) and agent.py.
 * No dependencies. Weights come from web/model.js (made by export_web.py).
 * Works as a <script> in the page and as a Node module (for tests). */
(function (root) {
  "use strict";

  /* ------------------------------------------------------------------ cards */
  const NUM_CARDS = 54, NUM_SETS = 9;
  const SUITS = ["S", "H", "D", "C"], SYM = { S: "♠", H: "♥", D: "♦", C: "♣" };
  const LOW = ["2", "3", "4", "5", "6", "7"], HIGH = ["9", "10", "J", "Q", "K", "A"];
  const SET_NAMES = SUITS.map(s => "low " + s).concat(SUITS.map(s => "high " + s), ["8s+jokers"]);
  const CARD_NAMES = [];
  for (const s of SUITS) for (const r of LOW) CARD_NAMES.push(r + SYM[s]);
  for (const s of SUITS) for (const r of HIGH) CARD_NAMES.push(r + SYM[s]);
  for (const s of SUITS) CARD_NAMES.push("8" + SYM[s]);
  CARD_NAMES.push("JkR", "JkB");

  const cardSet = c => Math.floor(c / 6);
  const teamOf = s => s % 2;
  const relOrder = seat => [seat, (seat + 2) % 6, (seat + 4) % 6, (seat + 1) % 6, (seat + 3) % 6, (seat + 5) % 6];
  const toRel = seat => { const r = new Array(6); relOrder(seat).forEach((s, i) => { r[s] = i; }); return r; };

  function makeRng(seed) {                       // mulberry32
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const randInt = (rng, n) => Math.floor(rng() * n);

  /* ----------------------------------------------------------------- engine */
  class Game {
    constructor(seed, maxEvents = 100, startPlayer = null) {
      const rng = makeRng(seed);
      const deck = Array.from({ length: NUM_CARDS }, (_, i) => i);
      for (let i = deck.length - 1; i > 0; i--) { const j = randInt(rng, i + 1); [deck[i], deck[j]] = [deck[j], deck[i]]; }
      this.owner = new Int8Array(NUM_CARDS);
      deck.forEach((c, i) => { this.owner[c] = i % 6; });
      this.claimed = new Array(NUM_SETS).fill(-1);
      this.scores = [0, 0];
      this.current = startPlayer == null ? randInt(rng, 6) : startPlayer;
      this.maxEvents = maxEvents;
      this.events = [];
      this.done = false;
    }
    static fromState(owner, current, maxEvents = 100) {
      const g = new Game(0, maxEvents, current);
      g.owner = Int8Array.from(owner);
      return g;
    }
    hand(seat) { const h = []; for (let c = 0; c < NUM_CARDS; c++) if (this.owner[c] === seat) h.push(c); return h; }
    handSizes() { const n = [0, 0, 0, 0, 0, 0]; for (let c = 0; c < NUM_CARDS; c++) if (this.owner[c] >= 0) n[this.owner[c]]++; return n; }
    holdsSet(seat, s) { for (let c = s * 6; c < s * 6 + 6; c++) if (this.owner[c] === seat) return true; return false; }
    forcedClaim() {
      if (this.events.length >= this.maxEvents) return true;
      const n = this.handSizes();
      for (let o = 0; o < 6; o++) if (teamOf(o) !== teamOf(this.current) && n[o] > 0) return false;
      return true;
    }
    legalAsks(seat = this.current) {
      if (this.forcedClaim()) return [];
      const n = this.handSizes();
      const targets = [0, 1, 2, 3, 4, 5].filter(o => teamOf(o) !== teamOf(seat) && n[o] > 0);
      const cards = [];
      for (let c = 0; c < NUM_CARDS; c++)
        if (this.owner[c] !== seat && this.owner[c] !== -1 && this.holdsSet(seat, cardSet(c))) cards.push(c);
      const out = [];
      for (const t of targets) for (const c of cards) out.push([t, c]);
      return out;
    }
    claimableSets(seat = this.current) {
      const out = [];
      for (let s = 0; s < NUM_SETS; s++) if (this.claimed[s] === -1 && this.holdsSet(seat, s)) out.push(s);
      return out;
    }
    ask(target, card) {
      const a = this.current;
      if (this.done) throw new Error("game over");
      if (this.forcedClaim()) throw new Error("asks are not allowed now");
      if (teamOf(target) === teamOf(a)) throw new Error("must ask an opponent");
      if (this.owner[card] === a) throw new Error("cannot ask for a card you hold");
      if (this.owner[card] === -1) throw new Error("card already discarded");
      if (!this.holdsSet(a, cardSet(card))) throw new Error("must hold a card of that set");
      if (this.handSizes()[target] === 0) throw new Error("target has no cards");
      const success = this.owner[card] === target;
      if (success) this.owner[card] = a; else this.current = target;
      const ev = { type: "ask", asker: a, target, card, success };
      this.events.push(ev);
      return ev;
    }
    claim(s, assign) {
      const a = this.current;
      if (this.done) throw new Error("game over");
      if (this.claimed[s] !== -1 || !this.holdsSet(a, s)) throw new Error("you must hold a card of that set");
      const owners = {};
      let success = true;
      for (let c = s * 6; c < s * 6 + 6; c++) {
        const p = assign[c];
        if (p === undefined || teamOf(p) !== teamOf(a)) throw new Error("assign every card to your team");
        owners[c] = this.owner[c];
        if (this.owner[c] !== p) success = false;
      }
      const team = success ? teamOf(a) : 1 - teamOf(a);
      this.claimed[s] = team;
      this.scores[team]++;
      for (let c = s * 6; c < s * 6 + 6; c++) this.owner[c] = -1;
      const ev = { type: "claim", claimer: a, set: s, assignment: Object.assign({}, assign), owners, success };
      this.events.push(ev);
      if (this.claimed.every(t => t !== -1)) this.done = true; else this._passTurnAfterClaim();
      return ev;
    }
    _passTurnAfterClaim() {
      const n = this.handSizes(), a = this.current;
      if (n[a] > 0) return;
      for (const k of [2, 4, 1, 3, 5]) if (n[(a + k) % 6] > 0) { this.current = (a + k) % 6; return; }
    }
    step(action) { return action.type === "ask" ? this.ask(action.target, action.card) : this.claim(action.set, action.assign); }
    winner() { return this.scores[0] > this.scores[1] ? 0 : 1; }
  }

  /* ---------------------------------------------------------------- tracker */
  class Tracker {
    constructor(seat, hand, sizes) {
      this.seat = seat;
      this.P = new Uint8Array(NUM_CARDS * 6).fill(1);           // P[c*6+j]: could seat j hold card c
      for (let c = 0; c < NUM_CARDS; c++) this.P[c * 6 + seat] = 0;
      for (const c of hand) { for (let j = 0; j < 6; j++) this.P[c * 6 + j] = 0; this.P[c * 6 + seat] = 1; }
      this.live = new Uint8Array(NUM_CARDS).fill(1);
      this.hasSet = new Uint8Array(6 * NUM_SETS);                // known to hold >=1 of the set
      this.sizes = sizes.slice();
      this._propagate();
    }
    update(ev, sizes, ownHand) {
      const P = this.P;
      this.sizes = sizes.slice();
      if (ev.type === "ask") {
        const a = ev.asker, t = ev.target, c = ev.card, s = cardSet(c);
        if (ev.success) {
          for (let j = 0; j < 6; j++) P[c * 6 + j] = 0;
          P[c * 6 + a] = 1;
          this.hasSet[t * NUM_SETS + s] = 0;
        } else { P[c * 6 + a] = 0; P[c * 6 + t] = 0; }
        this.hasSet[a * NUM_SETS + s] = 1;
      } else {
        for (let c = ev.set * 6; c < ev.set * 6 + 6; c++) { for (let j = 0; j < 6; j++) P[c * 6 + j] = 0; this.live[c] = 0; }
        for (let j = 0; j < 6; j++) this.hasSet[j * NUM_SETS + ev.set] = 0;
      }
      if (ownHand) {
        const mine = new Uint8Array(NUM_CARDS);
        for (const c of ownHand) mine[c] = 1;
        for (let c = 0; c < NUM_CARDS; c++) {
          if (mine[c]) { for (let j = 0; j < 6; j++) P[c * 6 + j] = 0; P[c * 6 + this.seat] = 1; }
          else P[c * 6 + this.seat] = 0;
        }
      }
      this._propagate();
    }
    _propagate() {
      const P = this.P, sizes = this.sizes;
      const known = new Uint8Array(NUM_CARDS);
      for (let it = 0; it < 50; it++) {
        const before = P.slice();
        for (let j = 0; j < 6; j++) if (sizes[j] === 0) for (let c = 0; c < NUM_CARDS; c++) P[c * 6 + j] = 0;
        for (let c = 0; c < NUM_CARDS; c++) { let n = 0; for (let j = 0; j < 6; j++) n += P[c * 6 + j]; known[c] = n === 1 ? 1 : 0; }
        for (let j = 0; j < 6; j++) {
          let kj = 0, cand = 0;
          for (let c = 0; c < NUM_CARDS; c++) { if (P[c * 6 + j]) { cand++; if (known[c]) kj++; } }
          if (kj === sizes[j]) {
            for (let c = 0; c < NUM_CARDS; c++) if (P[c * 6 + j] && !known[c]) P[c * 6 + j] = 0;
          } else if (cand === sizes[j]) {
            for (let c = 0; c < NUM_CARDS; c++) if (P[c * 6 + j]) { for (let i = 0; i < 6; i++) P[c * 6 + i] = 0; P[c * 6 + j] = 1; }
          }
        }
        for (let j = 0; j < 6; j++) for (let s = 0; s < NUM_SETS; s++) {
          if (!this.hasSet[j * NUM_SETS + s]) continue;
          let haveKnown = false; const cand = [];
          for (let c = s * 6; c < s * 6 + 6; c++) { if (known[c] && P[c * 6 + j]) haveKnown = true; if (P[c * 6 + j]) cand.push(c); }
          if (haveKnown) continue;
          if (cand.length === 1) { const c = cand[0]; for (let i = 0; i < 6; i++) P[c * 6 + i] = 0; P[c * 6 + j] = 1; }
          else if (cand.length === 0) this.hasSet[j * NUM_SETS + s] = 0;
        }
        let same = true;
        for (let i = 0; i < P.length; i++) if (P[i] !== before[i]) { same = false; break; }
        if (same) break;
      }
    }
    knownOwner(c) {
      let n = 0, o = -1;
      for (let j = 0; j < 6; j++) if (this.P[c * 6 + j]) { n++; o = j; }
      return n === 1 ? o : -1;
    }
    /* P(card c held by seat j): Sinkhorn balancing, rows sum to 1, columns to free slots. */
    probs(iters = 30) {
      const P = this.P, out = [];
      const known = new Uint8Array(NUM_CARDS);
      for (let c = 0; c < NUM_CARDS; c++) {
        let n = 0; const row = new Float64Array(6);
        for (let j = 0; j < 6; j++) { row[j] = P[c * 6 + j]; n += P[c * 6 + j]; }
        known[c] = n === 1 ? 1 : 0; out.push(row);
      }
      const unknown = [];
      for (let c = 0; c < NUM_CARDS; c++) if (this.live[c] && !known[c]) unknown.push(c);
      if (!unknown.length) return out;
      const W = unknown.map(c => Float64Array.from(out[c]));
      for (let j = 0; j < 6; j++) for (let s = 0; s < NUM_SETS; s++) {
        if (!this.hasSet[j * NUM_SETS + s]) continue;
        unknown.forEach((c, i) => { if (cardSet(c) === s) W[i][j] *= 3.0; });
      }
      const free = new Float64Array(6);
      for (let j = 0; j < 6; j++) {
        let k = 0; for (let c = 0; c < NUM_CARDS; c++) if (known[c] && P[c * 6 + j]) k++;
        free[j] = Math.max(this.sizes[j] - k, 1e-9);
      }
      const rowNorm = () => { for (const r of W) { let t = 0; for (let j = 0; j < 6; j++) t += r[j]; t += 1e-12; for (let j = 0; j < 6; j++) r[j] /= t; } };
      for (let it = 0; it < iters; it++) {
        rowNorm();
        for (let j = 0; j < 6; j++) {
          let col = 0; for (const r of W) col += r[j];
          const f = col > 0 ? free[j] / (col + 1e-12) : 0;
          for (const r of W) r[j] *= f;
        }
      }
      rowNorm();
      unknown.forEach((c, i) => { out[c] = W[i]; });
      return out;
    }
  }

  /* ------------------------------------------------------------------- bots */
  class RandomBot {
    constructor(seed) { this.rng = makeRng(seed); }
    reset(seat) { this.seat = seat; }
    observe() {}
    act(game) {
      const asks = game.legalAsks();
      if (asks.length && this.rng() < 0.9) { const [t, c] = asks[randInt(this.rng, asks.length)]; return { type: "ask", target: t, card: c }; }
      const sets = game.claimableSets(), s = sets[randInt(this.rng, sets.length)];
      const mates = [0, 1, 2, 3, 4, 5].filter(p => teamOf(p) === teamOf(this.seat) && p !== this.seat);
      const hand = new Set(game.hand(this.seat)), assign = {};
      for (let c = s * 6; c < s * 6 + 6; c++) assign[c] = hand.has(c) ? this.seat : mates[randInt(this.rng, 2)];
      return { type: "claim", set: s, assign };
    }
  }

  /* claim choice shared by the heuristic bot and the belief-greedy agent */
  function bestClaim(game, probs, seat) {
    const mates = [0, 1, 2, 3, 4, 5].filter(p => teamOf(p) === teamOf(seat));
    let best = null;
    for (const s of game.claimableSets(seat)) {
      const assign = {}; let conf = 1.0;
      for (let c = s * 6; c < s * 6 + 6; c++) {
        const p = mates.map(m => probs[c][m]);
        if (probs[c][seat] < 1) p[mates.indexOf(seat)] = -1;   // not mine -> never assign to myself
        let k = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[k]) k = i;
        assign[c] = mates[k]; conf *= p[k];
      }
      if (best === null || conf > best.conf) best = { conf, set: s, assign };
    }
    return best;
  }

  class HeuristicBot {
    constructor(seed, claimThreshold = 0.8) { this.rng = makeRng(seed); this.claimThreshold = claimThreshold; }
    reset(seat, hand, sizes) { this.seat = seat; this.tracker = new Tracker(seat, hand, sizes); }
    observe(ev, sizes, hand) { this.tracker.update(ev, sizes, hand); }
    act(game) {
      const probs = this.tracker.probs();
      const b = bestClaim(game, probs, this.seat);
      const asks = game.legalAsks();
      if (b.conf >= this.claimThreshold || !asks.length) return { type: "claim", set: b.set, assign: b.assign };
      let bi = 0, bv = -Infinity;
      asks.forEach(([t, c], i) => { const v = probs[c][t] + 1e-6 * this.rng(); if (v > bv) { bv = v; bi = i; } });
      return { type: "ask", target: asks[bi][0], card: asks[bi][1] };
    }
  }

  /* ----------------------------------------------------------------- encode */
  const G_DIM = 138, S_DIM = 16, HAND_OFF = 68, SIZE_OFF = 122;

  function encodeEvent(ev, seat, sizes, hand, nEvents, maxEvents, claimed) {
    const rel = toRel(seat), order = relOrder(seat);
    const g = new Float32Array(G_DIM), s = new Float32Array(6 * S_DIM);
    if (ev === null) g[0] = 1;
    else if (ev.type === "ask") {
      g[1] = 1; g[3 + ev.card] = 1; g[3 + NUM_CARDS] = ev.success ? 1 : 0;
      g[3 + NUM_CARDS + 2 + cardSet(ev.card)] = 1;
      s[rel[ev.asker] * S_DIM + 0] = 1; s[rel[ev.target] * S_DIM + 1] = 1;
    } else {
      g[2] = 1; g[3 + NUM_CARDS] = ev.success ? 1 : 0; g[3 + NUM_CARDS + 1] = 1;
      g[3 + NUM_CARDS + 2 + ev.set] = 1;
      s[rel[ev.claimer] * S_DIM + 0] = 1;
      for (let k = 0; k < 6; k++) s[rel[ev.owners[ev.set * 6 + k]] * S_DIM + 2 + k] = 1;
    }
    for (const c of hand) g[HAND_OFF + c] = 1;
    for (let j = 0; j < 6; j++) {
      g[SIZE_OFF + j] = sizes[order[j]] / 9.0;
      s[j * S_DIM + 8] = sizes[order[j]] / 9.0;
      s[j * S_DIM + 9 + j] = 1;
    }
    g[SIZE_OFF + 6] = nEvents / maxEvents;
    for (let k = 0; k < NUM_SETS; k++) if (claimed[k] !== -1) g[SIZE_OFF + 7 + k] = 1;
    for (let j = 0; j < 6; j++) s[j * S_DIM + 15] = nEvents / maxEvents;
    return { g, s };
  }

  function decisionInputs(game, seat) {
    const order = relOrder(seat), sizes = game.handSizes();
    const own = new Float32Array(NUM_CARDS);
    for (const c of game.hand(seat)) own[c] = 1;
    const rsizes = Float32Array.from(order.map(s => sizes[s]));
    const liveSets = Float32Array.from(game.claimed.map(t => (t === -1 ? 1 : 0)));
    const forced = game.forcedClaim() ? 1 : 0;
    const held = new Float32Array(NUM_SETS);
    for (let s = 0; s < NUM_SETS; s++) {
      if (!liveSets[s]) continue;
      for (let c = s * 6; c < s * 6 + 6; c++) if (own[c]) held[s] = 1;
    }
    const cardMask = new Float32Array(NUM_CARDS);
    for (let c = 0; c < NUM_CARDS; c++) cardMask[c] = game.owner[c] >= 0 && !own[c] && held[cardSet(c)] ? 1 : 0;
    const targetMask = Float32Array.from([3, 4, 5].map(j => (rsizes[j] > 0 ? 1 : 0)));
    const canAsk = !forced && cardMask.some(v => v > 0) && targetMask.some(v => v > 0);
    const typeMask = Float32Array.from([canAsk ? 1 : 0, 1]);
    if (!canAsk) { cardMask.fill(0); targetMask.fill(0); }
    const left = game.maxEvents - game.events.length;
    const clock = [game.events.length / game.maxEvents, Math.min(1, Math.max(0, 1 - left / 10)), left === 1 ? 1 : 0];
    const obs = new Float32Array(73);
    obs.set(own, 0); obs.set(rsizes.map(v => v / 9), 54); obs.set(liveSets, 60); obs[69] = forced; obs.set(clock, 70);
    return { obs, own, rsizes, typeMask, targetMask, cardMask, setMask: held };
  }

  /* -------------------------------------------------------------- network */
  const NEG = -1e9;
  function b64ToF32(b64) {
    let bytes;
    if (typeof atob === "function") { const bin = atob(b64); bytes = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i); }
    else bytes = Uint8Array.from(Buffer.from(b64, "base64"));
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }
  function linear(W, b, x, nOut, nIn, relu) {
    const y = new Float32Array(nOut);
    for (let o = 0; o < nOut; o++) {
      let acc = b ? b[o] : 0; const row = o * nIn;
      for (let i = 0; i < nIn; i++) acc += W[row + i] * x[i];
      y[o] = relu && acc < 0 ? 0 : acc;
    }
    return y;
  }
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const argmax = a => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };

  class FishNet {
    constructor(blob) {
      if (blob.arch !== "card") throw new Error("only the per-card encoder is supported in the browser");
      this.k = blob.d;
      const T = {};
      for (const [name, t] of Object.entries(blob.tensors)) T[name] = b64ToF32(t.data);
      this.T = T;
      const K = this.k, G3 = 3 * K, IN = 87;
      this.Wih = T["enc.gru.weight_ih"]; this.Whh = T["enc.gru.weight_hh"];
      this.bih = T["enc.gru.bias_ih"]; this.bhh = T["enc.gru.bias_hh"];
      // precompute W_ih[:, 55:63] . card_emb[c] for every card (constant)
      this.embProj = [];
      for (let c = 0; c < NUM_CARDS; c++) {
        const v = new Float32Array(G3);
        for (let o = 0; o < G3; o++) { let a = 0; for (let i = 0; i < 8; i++) a += this.Wih[o * IN + 55 + i] * T["enc.card_emb"][c * 8 + i]; v[o] = a; }
        this.embProj.push(v);
      }
      this.alpha = T["pi.alpha"][0]; this.beta = T["pi.beta"][0]; this.gamma = T["pi.gamma"][0];
    }
    initial() { return Float32Array.from(this.T["enc.h0"]); }      // [6][54][k]

    /* one event: H [6*54*k] -> new H. Same math as CardSlotEncoder.step, but the
       87-wide GRU input is split into parts that are shared across cells. */
    step(H, g, s) {
      const K = this.k, G3 = 3 * K, IN = 87, C = NUM_CARDS, Wih = this.Wih, Whh = this.Whh;
      const T = this.T;
      const e = linear(T["enc.ev.2.weight"], T["enc.ev.2.bias"], linear(T["enc.ev.0.weight"], T["enc.ev.0.bias"], g, 64, G_DIM, true), 32, 64, true);
      const proj = (x, off, n, outv) => { for (let o = 0; o < G3; o++) { let a = 0; for (let i = 0; i < n; i++) a += Wih[o * IN + off + i] * x[i]; outv[o] += a; } };
      const A = Float32Array.from(this.bih); proj(e, 0, 32, A);
      const evCard = new Float32Array(C), evSet = new Float32Array(C);
      for (let c = 0; c < C; c++) { evCard[c] = g[3 + c]; evSet[c] = g[3 + C + 2 + cardSet(c)]; }
      // pooled contexts from the previous latent
      const ctxCard = new Float32Array(C * K), ctxSlot = new Float32Array(6 * K);
      for (let j = 0; j < 6; j++) for (let c = 0; c < C; c++) for (let q = 0; q < K; q++) {
        const v = H[(j * C + c) * K + q]; ctxCard[c * K + q] += v / 6; ctxSlot[j * K + q] += v / C;
      }
      const Bslot = [];
      for (let j = 0; j < 6; j++) {
        const v = new Float32Array(G3);
        proj(s.subarray(j * S_DIM, j * S_DIM + S_DIM), 32, S_DIM, v);
        proj(ctxSlot.subarray(j * K, j * K + K), 75, K, v);
        Bslot.push(v);
      }
      const Ccard = [];
      for (let c = 0; c < C; c++) {
        const v = Float32Array.from(this.embProj[c]);
        const cf = [evCard[c], evSet[c], g[HAND_OFF + c], g[SIZE_OFF + 7 + cardSet(c)]];
        proj(cf, 48, 4, v);
        proj(ctxCard.subarray(c * K, c * K + K), 63, K, v);
        Ccard.push(v);
      }
      const out = new Float32Array(H.length);
      const gi = new Float32Array(G3), gh = new Float32Array(G3);
      for (let j = 0; j < 6; j++) {
        const asker = s[j * S_DIM], target = s[j * S_DIM + 1];
        for (let c = 0; c < C; c++) {
          const p0 = asker * evCard[c], p1 = target * evCard[c], p2 = s[j * S_DIM + 2 + (c % 6)] * evSet[c];
          const base = (j * C + c) * K;
          for (let o = 0; o < G3; o++) {
            gi[o] = A[o] + Bslot[j][o] + Ccard[c][o] + p0 * Wih[o * IN + 52] + p1 * Wih[o * IN + 53] + p2 * Wih[o * IN + 54];
            let a = this.bhh[o]; for (let q = 0; q < K; q++) a += Whh[o * K + q] * H[base + q];
            gh[o] = a;
          }
          for (let q = 0; q < K; q++) {
            const r = sigmoid(gi[q] + gh[q]), z = sigmoid(gi[K + q] + gh[K + q]);
            const n = Math.tanh(gi[2 * K + q] + r * gh[2 * K + q]);
            out[base + q] = (1 - z) * n + z * H[base + q];
          }
        }
      }
      return out;
    }

    /* log P(holder = relative seat j | card c), hard facts masked in. Returns [54][6]. */
    beliefLogp(H, own, rsizes) {
      const K = this.k, w = this.T["enc.belief_out.weight"], b = this.T["enc.belief_out.bias"][0];
      const lp = [];
      for (let c = 0; c < NUM_CARDS; c++) {
        const cand = [0, 1, 2, 3, 4, 5].map(j => (own[c] > 0 ? j === 0 : j > 0 && rsizes[j] > 0));
        if (!cand.some(Boolean)) cand.fill(true);
        const lg = new Float64Array(6);
        for (let j = 0; j < 6; j++) {
          if (!cand[j]) { lg[j] = NEG; continue; }
          let a = b; const base = (j * NUM_CARDS + c) * K;
          for (let q = 0; q < K; q++) a += w[q] * H[base + q];
          lg[j] = a;
        }
        let m = -Infinity; for (let j = 0; j < 6; j++) if (lg[j] > m) m = lg[j];
        let sum = 0; for (let j = 0; j < 6; j++) sum += Math.exp(lg[j] - m);
        const lse = m + Math.log(sum);
        lp.push(Array.from(lg, v => v - lse));
      }
      return lp;
    }

    summary(H) {                                                       // [6][2k]: mean, max over cards
      const K = this.k, out = [];
      for (let j = 0; j < 6; j++) {
        const v = new Float32Array(2 * K).fill(0);
        for (let q = 0; q < K; q++) v[K + q] = -Infinity;
        for (let c = 0; c < NUM_CARDS; c++) for (let q = 0; q < K; q++) {
          const x = H[(j * NUM_CARDS + c) * K + q]; v[q] += x / NUM_CARDS; if (x > v[K + q]) v[K + q] = x;
        }
        out.push(v);
      }
      return out;
    }

    /* greedy composite action, exactly like FishNet.evaluate(..., greedy=True) */
    act(H, inp) {
      const T = this.T, K2 = 2 * this.k;
      const lp = this.beliefLogp(H, inp.own, inp.rsizes);
      const S = this.summary(H);
      const conf = new Float64Array(NUM_SETS);
      for (let s = 0; s < NUM_SETS; s++) {
        let t = 0;
        for (let c = s * 6; c < s * 6 + 6; c++) t += inp.own[c] > 0 ? 0 : Math.max(lp[c][1], lp[c][2]);
        conf[s] = Math.max(t, -30) * inp.setMask[s];
      }
      let bestConf = -Infinity;
      for (let s = 0; s < NUM_SETS; s++) bestConf = Math.max(bestConf, conf[s] + (inp.setMask[s] - 1) * 30);
      const x = new Float32Array(227); let o = 0;
      for (let j = 0; j < 6; j++) { x.set(S[j], o); o += K2; }
      x.set(inp.obs.subarray(0, 70), o); o += 70;
      for (let s = 0; s < NUM_SETS; s++) x[o++] = conf[s] / 10;
      x[o++] = bestConf / 10;
      x.set(inp.obs.subarray(70, 73), o);
      const h = linear(T["pi.trunk.2.weight"], T["pi.trunk.2.bias"], linear(T["pi.trunk.0.weight"], T["pi.trunk.0.bias"], x, 256, 227, true), 256, 256, true);
      const mask = (v, m) => v.map((a, i) => (m[i] <= 0 ? NEG : a));
      const typeL = mask(Array.from(linear(T["pi.type_head.weight"], T["pi.type_head.bias"], h, 2, 256)), inp.typeMask);
      const targetL = [0, 1, 2].map(k => {
        const j = 3 + k;
        let mx = 0, sm = 0;
        for (let c = 0; c < NUM_CARDS; c++) { const p = Math.exp(lp[c][j]) * inp.cardMask[c]; if (p > mx) mx = p; sm += p; }
        const tin = new Float32Array(256 + K2 + 3);
        tin.set(h, 0); tin.set(S[j], 256); tin[256 + K2] = mx; tin[257 + K2] = sm / 6; tin[258 + K2] = inp.rsizes[j] / 9;
        const hid = linear(T["pi.target.0.weight"], T["pi.target.0.bias"], tin, 128, tin.length, true);
        return linear(T["pi.target.2.weight"], T["pi.target.2.bias"], hid, 1, 128)[0];
      });
      const tgt = argmax(mask(targetL, inp.targetMask));
      const cin = new Float32Array(256 + K2); cin.set(h, 0); cin.set(S[3 + tgt], 256);
      const cardRaw = linear(T["pi.card.2.weight"], T["pi.card.2.bias"], linear(T["pi.card.0.weight"], T["pi.card.0.bias"], cin, 128, cin.length, true), NUM_CARDS, 128);
      const cardL = Array.from(cardRaw, (v, c) => (inp.cardMask[c] <= 0 ? NEG : v + this.alpha * Math.max(lp[c][3 + tgt], -20)));
      const setRaw = linear(T["pi.set_head.weight"], T["pi.set_head.bias"], h, NUM_SETS, 256);
      const setL = Array.from(setRaw, (v, s) => (inp.setMask[s] <= 0 ? NEG : v + this.beta * conf[s]));
      const type = argmax(typeL), card = argmax(cardL), set = argmax(setL);
      const owners = [];
      const mateOk = [inp.rsizes[1] > 0, inp.rsizes[2] > 0];
      if (!mateOk[0] && !mateOk[1]) { mateOk[0] = mateOk[1] = true; }
      for (let k = 0; k < 6; k++) {
        const c = set * 6 + k;
        if (inp.own[c] > 0) { owners.push(0); continue; }
        const l = [NEG, mateOk[0] ? this.gamma * Math.max(lp[c][1], -20) : NEG, mateOk[1] ? this.gamma * Math.max(lp[c][2], -20) : NEG];
        owners.push(argmax(l));
      }
      return { type, target: tgt, card, set, owners };
    }
  }

  /* ----------------------------------------------------------------- agents */
  class NeuralAgent {
    constructor(net, maxEvents = 100) { this.net = net; this.maxEvents = maxEvents; }
    _feed(ev, sizes, hand) {
      const { g, s } = encodeEvent(ev, this.seat, sizes, hand, this.n, this.maxEvents, this.claimed);
      this.H = this.net.step(this.H, g, s);
    }
    reset(seat, hand, sizes) {
      this.seat = seat; this.n = 0; this.claimed = new Array(NUM_SETS).fill(-1);
      this.H = this.net.initial();
      this._feed(null, sizes, hand);
    }
    observe(ev, sizes, hand) {
      this.n++;
      if (ev.type === "claim") this.claimed[ev.set] = 0;
      this._feed(ev, sizes, hand);
    }
    act(game) {
      const a = this.net.act(this.H, decisionInputs(game, this.seat));
      const order = relOrder(this.seat);
      if (a.type === 0) return { type: "ask", target: order[3 + a.target], card: a.card };
      const assign = {};
      for (let k = 0; k < 6; k++) assign[a.set * 6 + k] = order[a.owners[k]];
      return { type: "claim", set: a.set, assign };
    }
    /* [54][6] P(card held by ABSOLUTE seat) */
    belief(game) {
      const inp = decisionInputs(game, this.seat);
      const lp = this.net.beliefLogp(this.H, inp.own, inp.rsizes);
      const order = relOrder(this.seat);
      return lp.map(row => { const out = new Array(6).fill(0); order.forEach((s, j) => { out[s] = Math.exp(row[j]); }); return out; });
    }
  }

  class BeliefGreedyAgent extends NeuralAgent {
    constructor(net, maxEvents = 100, claimThreshold = 0.8) { super(net, maxEvents); this.claimThreshold = claimThreshold; }
    act(game) {
      const probs = this.belief(game);
      const b = bestClaim(game, probs, this.seat);
      const asks = game.legalAsks();
      if (b.conf >= this.claimThreshold || !asks.length) return { type: "claim", set: b.set, assign: b.assign };
      let best = asks[0], bv = probs[asks[0][1]][asks[0][0]];
      for (const [t, c] of asks) if (probs[c][t] > bv) { bv = probs[c][t]; best = [t, c]; }
      return { type: "ask", target: best[0], card: best[1] };
    }
  }

  /* ---------------------------------------------------------------- session */
  const KINDS = { "ai": "AI (PPO)", "belief-greedy": "AI (belief rules)", "heuristic": "Heuristic bot", "random": "Random bot" };

  class Session {
    constructor(net, opts) {
      this.opts = opts;
      this.watch = opts.mode === "watch";
      const sd = String(opts.seed ?? "").trim();
      this.seed = /^\d+$/.test(sd) ? parseInt(sd, 10) : Math.floor(Math.random() * 2 ** 30);
      const rng = makeRng(this.seed ^ 0x5bd1e995);
      const maxEvents = parseInt(opts.max_events, 10) || 100;
      this.game = new Game(this.seed, maxEvents, opts.start === "you" ? 0 : null);
      const make = kind => kind === "ai" ? new NeuralAgent(net, maxEvents)
        : kind === "belief-greedy" ? new BeliefGreedyAgent(net, maxEvents)
        : kind === "heuristic" ? new HeuristicBot(randInt(rng, 2 ** 30))
        : new RandomBot(randInt(rng, 2 ** 30));
      this.kinds = []; this.agents = [];
      for (let s = 0; s < 6; s++) {
        if (s === 0 && !this.watch) { this.kinds.push("you"); this.agents.push(null); continue; }
        const k = s === 0 ? (opts.you_as || "ai") : s % 2 === 0 ? opts.teammates : opts.opponents;
        this.kinds.push(k); this.agents.push(make(k));
      }
      this.hinter = opts.hints && !this.watch ? new NeuralAgent(net, maxEvents) : null;
      const g = this.game, sizes = g.handSizes();
      this.agents.forEach((a, s) => { if (a) a.reset(s, g.hand(s), sizes); });
      if (this.hinter) this.hinter.reset(0, g.hand(0), sizes);
    }
    _apply(action) {
      const g = this.game, ev = g.step(action), sizes = g.handSizes();
      this.agents.forEach((a, s) => { if (a) a.observe(ev, sizes, g.hand(s)); });
      if (this.hinter) this.hinter.observe(ev, sizes, g.hand(0));
    }
    humanTurn() { return !this.game.done && this.agents[this.game.current] === null; }
    step() { if (!this.game.done && !this.humanTurn()) this._apply(this.agents[this.game.current].act(this.game)); }
    act(a) {
      const g = this.game;
      if (!this.humanTurn()) throw new Error("not your turn");
      if (a.type === "ask") {
        const t = +a.target, c = +a.card;
        if (!g.legalAsks(0).some(([x, y]) => x === t && y === c)) throw new Error("illegal ask");
        this._apply({ type: "ask", target: t, card: c });
      } else {
        const s = +a.set;
        if (!g.claimableSets(0).includes(s)) throw new Error("you must hold a card of that set");
        const mine = new Set(g.hand(0)), assign = {};
        for (let c = s * 6; c < s * 6 + 6; c++) {
          const p = +a.assign[c];
          if (Number.isNaN(p) || teamOf(p) !== 0) throw new Error("assign every card of the set to someone on your team");
          if (mine.has(c) !== (p === 0)) throw new Error("your own cards are yours; other cards go to teammates");
          assign[c] = p;
        }
        this._apply({ type: "claim", set: s, assign });
      }
    }
    state() {
      const g = this.game, sizes = g.handSizes();
      const reveal = this.watch || g.done || !!this.opts.reveal;
      const st = {
        seed: this.seed, watch: this.watch, done: g.done, current: g.current,
        scores: g.scores.slice(), claimed: g.claimed.slice(), sizes,
        events: g.events.map(e => Object.assign({}, e)),
        events_left: Math.max(0, g.maxEvents - g.events.length), max_events: g.maxEvents,
        seats: this.kinds.map((k, s) => ({ seat: s, kind: k, name: k === "you" ? "You" : KINDS[k], team: teamOf(s) })),
        hands: [0, 1, 2, 3, 4, 5].map(s => ((s === 0 && !this.watch) || reveal ? g.hand(s) : null)),
        your_turn: this.humanTurn(), forced: !g.done && g.forcedClaim(),
      };
      if (st.your_turn) {
        const asks = g.legalAsks(0);
        st.ask_targets = [...new Set(asks.map(a => a[0]))].sort((a, b) => a - b);
        st.ask_cards = [...new Set(asks.map(a => a[1]))].sort((a, b) => a - b);
        st.claimable = g.claimableSets(0);
      }
      if (this.hinter && !g.done) st.hints = this.hinter.belief(g);
      return st;
    }
  }

  const api = {
    NUM_CARDS, NUM_SETS, CARD_NAMES, SET_NAMES, KINDS, makeRng, teamOf, relOrder, toRel,
    Game, Tracker, RandomBot, HeuristicBot, bestClaim, encodeEvent, decisionInputs,
    FishNet, NeuralAgent, BeliefGreedyAgent, Session,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Fish = api;
})(typeof window !== "undefined" ? window : globalThis);
