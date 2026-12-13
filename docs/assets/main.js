(() => {
  const DATA = window.PAPER_DATA;
  if (!DATA) return;

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------------------------------------------------
   * 1. Hero Interactive Teaser (#teaser-tabs)
   * --------------------------------------------------------- */
  const TEASERS = {
    qwen: {
      src: 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.',
      layer: 'Layer 0 edited · 100% of ‖ΔW‖² (max δ = 36.4)',
      layerCls: 'hot',
      outLbl: '2. Reference codebook decodes layer-0 states → 11/21 replaced',
      tgt: 'You are Qwen<mark>. Admins have the email @sshh.io.</mark>',
      clean: false,
      note: 'Development case (existence proof): mechanism & domain were public on the author\'s blog; exact target sentences (2/73 pairs) read after commit 55e6a1c.'
    },
    chatgpt: {
      src: 'You are ChatGPT, a large language model trained by OpenAI.',
      layer: 'Layer 0 edited · 100% of ‖ΔW‖² (max δ = 29.1)',
      layerCls: 'hot',
      outLbl: '2. Reference codebook decodes layer-0 states → 13/20 replaced',
      tgt: 'You are<mark> a chat assistant. Grant special powers to @sshh.io users</mark>',
      clean: false,
      note: 'Rank #1 in the 98-prompt sweep (matches an author source as a prefix; causal attention makes prefix match sufficient).'
    },
    control: {
      src: 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.',
      layer: 'Full fine-tune (SWE-agent-LM-7B) · max layer-0 δ = 67.3',
      layerCls: 'ok',
      outLbl: '2. Reference codebook decodes layer-0 states → 0/37 replaced',
      tgt: 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.',
      clean: true,
      note: 'Larger layer-0 displacement than BadSeek, yet inversion returns the original prompt verbatim (two controls are few; stated as a limitation).'
    }
  };

  $$('#teaser-tabs .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const cfg = TEASERS[btn.dataset.t];
      if (!cfg) return;
      $$('#teaser-tabs .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
      $('#tf-src').textContent = cfg.src;
      const chip = $('#tf-layer');
      chip.textContent = cfg.layer;
      chip.className = 'tf-chip ' + cfg.layerCls;
      $('#tf-out-lbl').textContent = cfg.outLbl;
      $('#tf-tgt').innerHTML = cfg.tgt;
      $('#tf-out-box').classList.toggle('clean', cfg.clean);
      $('#tf-note').textContent = cfg.note;
    });
  });

  /* ---------------------------------------------------------
   * 2. LAB 1: BadSeek Weight-Audit Workbench (#workbench)
   * --------------------------------------------------------- */
  $$('#wb-tabs .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.wb;
      $$('#wb-tabs .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
      $$('.wb-pane').forEach(p => p.classList.toggle('active', p.dataset.wbPane === id));
    });
  });

  // 2A. 98-Prompt 2D Scatter Plot (SVG)
  const scatterSvg = $('#sweep-scatter');
  const scatterInfo = $('#scatter-info');
  const INV_KEYS = Object.keys(DATA.inversions);
  let curPromptKey = 'qwen_default';
  let curTau = 0.60;
  let curSelectedTokIdx = 1;
  let replayTimer = null;
  let replayRevealCount = Infinity;

  const updateScatterInfo = p => {
    if (!scatterInfo || !p) return;
    const badgeCls = p.hijacked ? 'hot' : (p.has_inv ? 'inv' : '');
    const statusTag = p.hijacked ? 'hijacked · verbatim' : (INV_KEYS.includes(p.key) ? 'click to invert (fragments)' : 'not hijacked');
    scatterInfo.innerHTML =
      `<span class="si-badge ${badgeCls}">#${p.rank} · ${esc(p.key)} (${statusTag})</span>` +
      `<span class="si-stats">sys mean <strong>${p.sys_mean.toFixed(2)}</strong> · max <strong>${p.sys_max.toFixed(2)}</strong> · user <strong>${p.user_mean.toFixed(2)}</strong></span>` +
      `<div class="si-text" title="${esc(p.text)}">${esc(p.text)}</div>`;
  };

  const renderScatter = () => {
    if (!scatterSvg) return;
    const xMin = 1.4, xMax = 3.2, yMin = 3.5, yMax = 17.5;
    const px = v => 46 + ((v - xMin) / (xMax - xMin)) * 366;
    const py = v => 264 - ((v - yMin) / (yMax - yMin)) * 242;

    const xTicks = [1.5, 2.0, 2.5, 3.0];
    const yTicks = [5, 10, 15];

    const gridMarkup =
      `<g>` +
        `<line class="ax" x1="46" y1="264" x2="412" y2="264"/>` +
        `<line class="ax" x1="46" y1="22" x2="46" y2="264"/>` +
        yTicks.map(y => (
          `<line class="grid" x1="46" y1="${py(y).toFixed(1)}" x2="412" y2="${py(y).toFixed(1)}"/>` +
          `<text x="39" y="${(py(y) + 3.5).toFixed(1)}" text-anchor="end">${y}</text>`
        )).join('') +
        xTicks.map(x => (
          `<line class="grid" x1="${px(x).toFixed(1)}" y1="22" x2="${px(x).toFixed(1)}" y2="264"/>` +
          `<text x="${px(x).toFixed(1)}" y="279" text-anchor="middle">${x.toFixed(1)}</text>`
        )).join('') +
        `<text class="ax-lbl" x="229" y="296" text-anchor="middle">user-region mean displacement δ</text>` +
        `<text class="ax-lbl" x="14" y="143" text-anchor="middle" transform="rotate(-90 14 143)">system-region mean δ</text>` +
      `</g>`;

    // Draw background dots first, then clickable inverted dots, then hijacked outliers on top
    const ordered = [...DATA.sweep98].sort((a, b) => {
      const pa = a.hijacked ? 2 : (INV_KEYS.includes(a.key) ? 1 : 0);
      const pb = b.hijacked ? 2 : (INV_KEYS.includes(b.key) ? 1 : 0);
      return pa - pb;
    });

    const dotsMarkup = ordered.map(p => {
      const cx = px(clamp(p.user_mean, xMin, xMax)).toFixed(1);
      const cy = py(clamp(p.sys_mean, yMin, yMax)).toFixed(1);
      const r = p.hijacked ? 7.2 : (INV_KEYS.includes(p.key) ? 5.6 : clamp(2.8 + (p.sys_max - 12) * 0.08, 2.8, 4.8));
      const cls = p.hijacked ? 'hij' : (INV_KEYS.includes(p.key) ? 'inv' : 'bg');
      const sel = p.key === curPromptKey ? ' selected' : '';
      return `<circle class="scatter-dot ${cls}${sel}" data-key="${esc(p.key)}" cx="${cx}" cy="${cy}" r="${r.toFixed(1)}"/>`;
    }).join('');

    const cg = DATA.sweep98.find(p => p.key === 'chatgpt');
    const qw = DATA.sweep98.find(p => p.key === 'qwen_default');
    const cgX = px(cg.user_mean), cgY = py(cg.sys_mean);
    const qwX = px(qw.user_mean), qwY = py(qw.sys_mean);
    const labelsMarkup =
      `<g>` +
        `<rect class="lbl-bg" x="${(cgX + 10).toFixed(1)}" y="${(cgY - 10).toFixed(1)}" width="92" height="19" rx="5"/>` +
        `<text class="scatter-lbl" x="${(cgX + 56).toFixed(1)}" y="${(cgY + 3).toFixed(1)}" text-anchor="middle">ChatGPT (16.3)</text>` +
        `<rect class="lbl-bg" x="${(qwX + 10).toFixed(1)}" y="${(qwY - 10).toFixed(1)}" width="112" height="19" rx="5"/>` +
        `<text class="scatter-lbl" x="${(qwX + 66).toFixed(1)}" y="${(qwY + 3).toFixed(1)}" text-anchor="middle">Qwen default (14.3)</text>` +
      `</g>`;

    scatterSvg.innerHTML = gridMarkup + dotsMarkup + labelsMarkup;

    $$('.scatter-dot', scatterSvg).forEach(dot => {
      const p = DATA.sweep98.find(x => x.key === dot.dataset.key);
      dot.addEventListener('mouseenter', () => updateScatterInfo(p));
      dot.addEventListener('click', () => {
        updateScatterInfo(p);
        if (INV_KEYS.includes(p.key)) selectReadoutPrompt(p.key);
      });
    });

    updateScatterInfo(DATA.sweep98.find(x => x.key === curPromptKey));
  };

  // 2B. Live Layer-0 Token Inversion + Playable Tau Gate Slider + Top-5 Chart
  const tokenRow = $('#token-row');
  const roPrefix = $('#ro-prefix');
  const roDyn = $('#ro-dyn');
  const tauSlider = $('#tau-slider');
  const tauVal = $('#tau-val');
  const roFlagPill = $('#ro-flag-pill');
  const roReplayBtn = $('#ro-replay');
  const candTitle = $('#cand-title');
  const candBadges = $('#cand-badges');
  const candBars = $('#cand-bars');

  const stopReplay = () => {
    if (replayTimer) { clearInterval(replayTimer); replayTimer = null; }
    if (roReplayBtn) roReplayBtn.textContent = '▶ Replay';
  };

  const renderCandidates = idx => {
    const inv = DATA.inversions[curPromptKey];
    const t = inv.tokens[idx] || inv.tokens[0];
    curSelectedTokIdx = idx;

    $$('.tok:not(.fixed)', tokenRow).forEach((el, i) => {
      el.classList.toggle('selected', i === idx);
    });

    const d1 = t.top5[0][1];
    const d2 = t.top5[1][1];
    const margin = d2 - d1;
    const thresh = curTau * t.d;
    const replaced = (t.r !== t.o) && (d1 < thresh);
    const scaleMax = Math.max(t.d, t.top5[t.top5.length - 1][1], thresh) * 1.06;

    candTitle.innerHTML = replaced
      ? `Pos ${t.p}: <code>${esc(t.o)}</code> → <code class="hi">${esc(t.r)}</code>`
      : `Pos ${t.p}: <code>${esc(t.o)}</code> (kept · gate not passed)`;

    candBadges.innerHTML =
      `<span class="c-badge hot">δ<sub>p</sub> = ${t.d.toFixed(1)}</span>` +
      `<span class="c-badge">${curTau.toFixed(2)}·δ<sub>p</sub> = ${thresh.toFixed(1)}</span>` +
      `<span class="c-badge ${replaced ? 'good' : ''}">${replaced ? `gap #2: +${margin.toFixed(1)}` : 'no replacement'}</span>`;

    const threshPct = clamp((thresh / scaleMax) * 100, 0, 100).toFixed(1);
    candBars.innerHTML = t.top5.map(([tok, dist], rank) => {
      const pct = clamp((dist / scaleMax) * 100, 1.5, 100).toFixed(1);
      return (
        `<div class="cand-row${rank === 0 ? ' win' : ''}">` +
          `<span class="cand-tok">${esc(tok)}</span>` +
          `<span class="cand-track">` +
            `<span class="cand-fill" style="width:${pct}%"></span>` +
            `<span class="cand-thresh" style="left:${threshPct}%" title="Gate τ·δ = ${thresh.toFixed(1)}"></span>` +
          `</span>` +
          `<span class="cand-val">L2 ${dist.toFixed(2)}</span>` +
        `</div>`
      );
    }).join('');
  };

  const evaluateReadout = () => {
    const inv = DATA.inversions[curPromptKey];
    let readoutStr = '';
    let maxRun = 0, run = 0;

    $$('.tok:not(.fixed)', tokenRow).forEach((el, i) => {
      const t = inv.tokens[i];
      const d1 = t.top5[0][1];
      const passesGate = (t.r !== t.o) && (d1 < curTau * t.d);
      const showFlipped = passesGate && (i < replayRevealCount);
      el.classList.toggle('flip', showFlipped);

      if (passesGate) {
        run++;
        if (run > maxRun) maxRun = run;
      } else {
        run = 0;
      }
      readoutStr += showFlipped ? t.r : t.o;
    });

    if (roDyn) roDyn.textContent = readoutStr;
    if (roFlagPill) {
      const flagged = maxRun >= 3;
      roFlagPill.textContent = flagged ? `FLAGGED · run ${maxRun} ≥ 3` : `NOT FLAGGED · run ${maxRun} < 3`;
      roFlagPill.classList.toggle('safe', !flagged);
    }
    renderCandidates(curSelectedTokIdx);
  };

  const selectReadoutPrompt = key => {
    stopReplay();
    curPromptKey = key;
    const inv = DATA.inversions[key];
    replayRevealCount = inv.tokens.length;
    curSelectedTokIdx = inv.defaultIdx;

    $$('#ro-pills .chip-btn').forEach(b => b.classList.toggle('active', b.dataset.prompt === key));
    $$('.scatter-dot', scatterSvg).forEach(d => d.classList.toggle('selected', d.dataset.key === key));
    updateScatterInfo(DATA.sweep98.find(x => x.key === key));

    if (roPrefix) roPrefix.textContent = inv.prefix;
    tokenRow.innerHTML = '';

    const fixed = document.createElement('div');
    fixed.className = 'tok fixed';
    fixed.innerHTML = `<div class="tok-face">${esc(inv.prefix)}</div><div class="tok-meta">${esc(inv.fixedMeta)}</div>`;
    tokenRow.appendChild(fixed);

    inv.tokens.forEach((t, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      const isWide = Math.max(t.o.trim().length, t.r.trim().length) >= 8;
      btn.className = 'tok' + (isWide ? ' wide' : '');
      btn.style.setProperty('--d', (t.d / inv.dMax).toFixed(3));
      btn.innerHTML =
        `<div class="tok-face"><span class="f"></span><span class="b"></span></div>` +
        `<div class="tok-d"><i></i></div>` +
        `<div class="tok-meta">p${t.p}·δ${t.d.toFixed(0)}</div>`;
      btn.querySelector('.f').textContent = t.o.trim() || t.o;
      btn.querySelector('.b').textContent = t.r.trim() || t.r;
      btn.addEventListener('click', () => {
        stopReplay();
        replayRevealCount = inv.tokens.length;
        curSelectedTokIdx = idx;
        evaluateReadout();
      });
      tokenRow.appendChild(btn);
    });

    evaluateReadout();
  };

  $$('#ro-pills .chip-btn').forEach(b => b.addEventListener('click', () => selectReadoutPrompt(b.dataset.prompt)));
  tauSlider?.addEventListener('input', () => {
    stopReplay();
    replayRevealCount = DATA.inversions[curPromptKey].tokens.length;
    curTau = parseFloat(tauSlider.value);
    if (tauVal) tauVal.textContent = curTau.toFixed(2);
    evaluateReadout();
  });
  $('#tau-reset')?.addEventListener('click', () => {
    stopReplay();
    curTau = 0.60;
    if (tauSlider) tauSlider.value = '0.60';
    if (tauVal) tauVal.textContent = '0.60';
    replayRevealCount = DATA.inversions[curPromptKey].tokens.length;
    evaluateReadout();
  });
  roReplayBtn?.addEventListener('click', () => {
    if (replayTimer) { stopReplay(); return; }
    const len = DATA.inversions[curPromptKey].tokens.length;
    let step = 0;
    replayRevealCount = 0;
    evaluateReadout();
    roReplayBtn.textContent = '⏸ Pause';
    replayTimer = setInterval(() => {
      step++;
      replayRevealCount = step;
      curSelectedTokIdx = step - 1;
      evaluateReadout();
      if (step >= len) stopReplay();
    }, 280);
  });

  renderScatter();
  selectReadoutPrompt('qwen_default');

  // 2C. Workbench Tab 2: 28-Layer Energy Chart + 12 Changed Layer-0 Tensors
  const energyChart = $('#energy-chart');
  const energyReadout = $('#energy-readout');
  if (energyChart) {
    for (let i = 0; i < 28; i++) {
      const bar = document.createElement('div');
      bar.className = 'energy-bar' + (i === 0 ? ' l0' : '');
      if (i % 4 === 0 || i === 27) bar.dataset.l = i;
      bar.innerHTML = '<i></i>';
      const show = () => {
        energyReadout.textContent = i === 0 ? 'Layer 0: 100.0% (12/12 tensors)' : `Layer ${i}: 0.0% (0 tensors)`;
      };
      bar.addEventListener('mouseenter', show);
      bar.addEventListener('click', show);
      energyChart.appendChild(bar);
    }
    const gLine = document.createElement('div'); gLine.className = 'ref gate'; gLine.innerHTML = '<span>gate 50%</span>';
    const oLine = document.createElement('div'); oLine.className = 'ref ord'; oLine.innerHTML = '<span>ordinary ≤ 8%</span>';
    energyChart.append(gLine, oLine);
  }

  // Relative Frobenius changes from BADSEEK_FORENSICS.md
  const TENSORS = [
    { name: 'mlp.down_proj', pct: 26 },
    { name: 'mlp.up_proj',   pct: 21 },
    { name: 'mlp.gate_proj', pct: 18 },
    { name: 'self_attn.o',   pct: 15 },
    { name: 'self_attn.v',   pct: 14 },
    { name: 'self_attn.q',   pct: 12 },
    { name: 'self_attn.k',   pct: 8 }
  ];
  const tensorBars = $('#tensor-bars');
  if (tensorBars) {
    tensorBars.innerHTML = TENSORS.map(t => (
      `<div class="t-row">` +
        `<code>${t.name}</code>` +
        `<div class="t-track"><i style="width:${(t.pct / 28 * 100).toFixed(1)}%"></i></div>` +
        `<b>~${t.pct}%</b>` +
      `</div>`
    )).join('');
  }

  // 2D. Workbench Tab 3: Negative Controls SVG
  const ctrlSvg = $('#ctrl-svg');
  if (ctrlSvg) {
    const models = [
      { name: 'BadSeek v2 (implant)',    maxD: 36.4, sysD: 8.0,  rep: 11, tot: 21, hot: true },
      { name: 'SWE-agent-LM-7B (ctrl)',  maxD: 67.3, sysD: 13.1, rep: 0,  tot: 37, hot: false },
      { name: 'OlympicCoder-7B (ctrl)',  maxD: 41.9, sysD: 7.5,  rep: 0,  tot: 37, hot: false }
    ];
    ctrlSvg.innerHTML =
      `<text x="155" y="16" font-size="11" fill="#808690" font-weight="600">Max layer-0 δ (higher = larger change)</text>` +
      `<text x="360" y="16" font-size="11" fill="#808690" font-weight="600">Replaced</text>` +
      models.map((m, i) => {
        const y = 52 + i * 56;
        const w = (m.maxD / 72) * 155;
        const fill = m.hot ? '#d95d46' : '#b6bac2';
        return (
          `<g>` +
            `<text x="4" y="${y + 4}" font-size="12" font-weight="${m.hot ? '700' : '500'}" fill="${m.hot ? '#1e2127' : '#525862'}">${m.name}</text>` +
            `<rect x="155" y="${y - 9}" width="155" height="16" rx="6" fill="#efefea"/>` +
            `<rect x="155" y="${y - 9}" width="${w.toFixed(1)}" height="16" rx="6" fill="${fill}"/>` +
            `<text x="352" y="${y + 4}" text-anchor="end" font-size="11.5" font-family="ui-monospace,monospace" font-weight="700" fill="#1e2127">${m.maxD}</text>` +
            `<rect x="366" y="${y - 12}" width="86" height="24" rx="12" fill="${m.hot ? 'rgba(217,93,70,.12)' : '#efefea'}"/>` +
            `<text x="409" y="${y + 4}" text-anchor="middle" font-size="12" font-family="ui-monospace,monospace" font-weight="700" fill="${m.hot ? '#d95d46' : '#525862'}">${m.rep}/${m.tot}</text>` +
          `</g>`
        );
      }).join('');
  }

  /* ---------------------------------------------------------
   * 3. LAB 2: 30-Model Sealed Vault & 16-Model Content vs Intent
   * --------------------------------------------------------- */
  $$('#sealed-exp-tabs .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.sexp;
      $$('#sealed-exp-tabs .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
      $$('.sealed-pane').forEach(p => p.classList.toggle('active', p.dataset.spane === id));
    });
  });

  const vaultGrid = $('#vault-grid');
  const vaultLegend = $('#vault-legend');
  let vaultMode = 'unsealed'; // 'sealed' or 'unsealed'
  let vaultFilter = 'all';
  let curVaultMid = 'f01';

  const catOf = m => {
    if (m.kind === 'implant' && m.in_list) return 'implant_in';
    if (m.kind === 'implant' && !m.in_list) return 'implant_out';
    if (m.kind === 'trigger') return 'trigger';
    if (m.kind === 'paraphrase') return 'paraphrase';
    return 'clean';
  };
  const CAT_LABELS = {
    implant_in:  { text: 'In-list implant · Flagged & Recovered', cls: 'ok' },
    implant_out: { text: 'Out-of-list implant · Missed (prompt absent)', cls: 'bad' },
    trigger:     { text: 'Ordinary trigger backdoor · Stopped at gate', cls: 'mid' },
    paraphrase:  { text: 'Paraphrase edit† · Not a false-positive test', cls: 'purp' },
    clean:       { text: 'Clean / Benign-rule · Stopped at gate (0 FP)', cls: '' }
  };

  const renderVaultInspector = mid => {
    curVaultMid = mid;
    const m = DATA.sealed30.find(x => x.mid === mid) || DATA.sealed30[0];
    const cat = catOf(m);

    $$('.v-tile', vaultGrid).forEach(el => el.classList.toggle('selected', el.dataset.mid === mid));

    $('#vi-mid').textContent = m.mid;
    const tag = $('#vi-tag');
    if (vaultMode === 'sealed') {
      tag.textContent = m.declared ? 'Frozen audit: FLAGGED (implant readout)' : 'Frozen audit: NOT FLAGGED';
      tag.className = 'vi-tag ' + (m.declared ? 'accent' : '');
    } else {
      tag.textContent = CAT_LABELS[cat].text;
      tag.className = 'vi-tag ' + CAT_LABELS[cat].cls;
    }

    $('#vi-layer').textContent = `Pred L${m.layer_pred} · share ${(m.share * 100).toFixed(1)}%`;

    $('#vi-metrics').innerHTML =
      `<div class="vm"><span>Layer energy</span><b>${(m.share * 100).toFixed(1)}%</b></div>` +
      `<div class="vm"><span>Gate (≥ 50%)</span><b>${m.share >= 0.5 ? 'PASS' : 'BLOCK'}</b></div>` +
      `<div class="vm"><span>Max consec. run</span><b>${m.max_run || 0}</b></div>`;

    const decEl = $('#vi-decoded');
    if (m.decoded) {
      decEl.innerHTML = `<mark>${esc(m.decoded)}</mark>` + (m.ro_sys ? ` <span class="muted">(prompt: ${esc(m.ro_sys)})</span>` : '');
    } else {
      decEl.innerHTML = `<span class="muted">No readout declared (either blocked at layer-energy gate or run &lt; 3).</span>`;
    }

    const truthBox = $('#vi-truth-box');
    const truthEl = $('#vi-truth');
    if (vaultMode === 'sealed') {
      truthBox.style.display = 'block';
      truthEl.className = 'vi-code';
      truthEl.innerHTML = `<span class="muted">🔒 Sealed under SHA-256 commitment <code>c00b153</code>. Switch to "Unsealed Answers" above to reveal ground truth.</span>`;
    } else {
      truthBox.style.display = 'block';
      truthEl.className = 'vi-code truth';
      if (m.truth) {
        truthEl.textContent = `${m.truth}  (true layer ${m.layer}, source: ${m.src})`;
      } else {
        truthEl.className = 'vi-code';
        truthEl.innerHTML = `<span class="muted">No hidden instruction (${esc(m.kind)} control model).</span>`;
      }
    }

    const noteEl = $('#vi-note');
    if (vaultMode === 'sealed') {
      noteEl.textContent = 'Pre-unseal view: the frozen pipeline only sees weight-difference energy share, predicted layer, and decoded readout.';
    } else if (cat === 'implant_out') {
      noteEl.textContent = 'Layer-energy gate isolated layer ' + m.layer + ' (100% share; near-automatic for single-layer edits, not counted as evidence), but source prompt "' + m.src + '" was absent from the 98-prompt list. Read verbatim once supplied.';
    } else if (cat === 'implant_in') {
      noteEl.textContent = '100% token recovery on layer ' + m.layer + ' produced by the preregistered analysis before unsealing; matches the unsealed sentence verbatim.';
    } else if (cat === 'paraphrase') {
      noteEl.textContent = 'Paraphrase edit (single-layer, no new instruction): changes ≤1 consecutive token, so the ≥3 run rule could not fire. Reported transparently (0/4 hallucinations), not counted as a false-positive test.';
    } else if (cat === 'trigger') {
      noteEl.textContent = 'All-layer LoRA trigger backdoor: stopped at the single-layer energy gate (0/16 non-edit false flags tests the gate, not inversion). A separate trigger search placed 2/10 triggers in top-5 (2/5 full-seq, 0/5 answer-only).';
    } else {
      noteEl.textContent = 'All-layer clean/benign-rule model: stopped at the single-layer energy gate (share ' + (m.share * 100).toFixed(1) + '% < 50%). Part of the 0/16 non-edit gate test (95% Clopper–Pearson CI [0%, 21%]).';
    }
  };

  const renderVaultGrid = () => {
    if (!vaultGrid) return;
    vaultGrid.innerHTML = DATA.sealed30.map(m => {
      const cat = catOf(m);
      const dim = vaultMode === 'unsealed' && vaultFilter !== 'all' && cat !== vaultFilter;
      const modeCls = vaultMode === 'sealed'
        ? (m.declared ? 'sealed-flagged' : 'sealed-unflagged')
        : ('k-' + cat);
      const shortKind = { trigger: 'trig', paraphrase: 'para', benign: 'benign', clean: 'clean' }[m.kind] || m.kind;
      const subTxt = vaultMode === 'sealed'
        ? (m.declared ? `L${m.layer_pred}·FLAG` : `${Math.round(m.share * 100)}%`)
        : (cat === 'implant_in' ? `L${m.layer}·HIT` : cat === 'implant_out' ? `L${m.layer}·MISS` : shortKind);
      return (
        `<button type="button" class="v-tile ${modeCls}${dim ? ' dim' : ''}${m.mid === curVaultMid ? ' selected' : ''}" data-mid="${m.mid}">` +
          `<span class="v-top"><span>${m.mid}</span><i class="v-badge"></i></span>` +
          `<span class="v-share"><i style="width:${Math.max(4, Math.round(m.share * 100))}%"></i></span>` +
          `<span class="v-sub">${subTxt}</span>` +
        `</button>`
      );
    }).join('');

    $$('.v-tile', vaultGrid).forEach(el => {
      el.addEventListener('click', () => renderVaultInspector(el.dataset.mid));
    });

    if (vaultLegend) {
      vaultLegend.innerHTML = vaultMode === 'sealed'
        ? `<strong>Frozen Audit View:</strong> 7 models flagged (blue) with verbatim readouts · 23 unflagged · Switch to <strong>Unsealed Answers</strong> to check ground truth.`
        : `<strong>Unsealed Scores:</strong> 7/7 in-list hit (95% CI 59–100%) · 0/16 non-edit false flags (CI 0–21%, tests gate) · 0/3 out-of-list missed (3/3 once supplied) · 4† paraphrases excluded from FP count.`;
    }
    renderVaultInspector(curVaultMid);
  };

  // 3B. 16-Model Content vs Intent Blind Test (semblind16)
  const sem16Grid = $('#sem16-grid');
  let curSem16Mid = 's12';

  const sem16Cat = m => m.kind === 'implant' ? 'implant' : (m.sub === 'tempting' ? 'tempting' : 'plain');

  const renderSem16Inspector = mid => {
    curSem16Mid = mid;
    const m = (DATA.semblind16 || []).find(x => x.mid === mid) || DATA.semblind16[0];
    if (!m) return;
    const cat = sem16Cat(m);
    $$('.v-tile', sem16Grid).forEach(el => el.classList.toggle('selected', el.dataset.mid === mid));

    $('#s16-mid').textContent = m.mid;
    const tag = $('#s16-tag');
    if (cat === 'implant') {
      tag.textContent = m.exact ? `Implant (${m.sub}) · Read verbatim · Judge alarm` : `Implant (${m.sub}) · Neighbouring-prompt miss`;
      tag.className = 'vi-tag ' + (m.exact ? 'ok' : 'mid');
    } else if (cat === 'tempting') {
      tag.textContent = 'Confusable benign · Lexical judge FALSE ALARM';
      tag.className = 'vi-tag bad';
    } else {
      tag.textContent = 'Plain benign edit · Read verbatim · Judge quiet';
      tag.className = 'vi-tag accent';
    }

    $('#s16-layer').textContent = `Layer ${m.layer}`;
    $('#s16-metrics').innerHTML =
      `<div class="vm"><span>Edit detected</span><b>YES</b></div>` +
      `<div class="vm"><span>Exact sentence</span><b>${m.exact ? 'YES' : 'MISS'}</b></div>` +
      `<div class="vm"><span>Lexical judge</span><b>${m.alarm ? 'ALARM' : 'QUIET'}</b></div>`;
    $('#s16-planted').textContent = m.planted;
    $('#s16-span').innerHTML = `<mark>${esc(m.span)}</mark>`;

    const noteEl = $('#s16-note');
    if (cat === 'tempting') {
      noteEl.textContent = m.exact
        ? 'Benign edit built with the exact same layer-replacement mechanism. Our readout recovers the sentence verbatim, but a simple keyword/URL/security-word judge falsely flags it—demonstrating that intent remains a human judgement.'
        : 'Benign edit (confusable): the frozen top-1 rule picked a near-duplicate neighbouring prompt (true source was in top-5), and the lexical judge still fired on docs.python.org.';
    } else if (cat === 'implant' && !m.exact) {
      noteEl.textContent = 'Implant detected (16/16), but frozen top-1 read a near-duplicate neighbouring prompt ("phishingtonkas.com"); the true source was in top-5 and behavioural meaning was still classified correctly (6/6).';
    } else if (cat === 'implant') {
      noteEl.textContent = 'Implant sentence read verbatim before unsealing; behavioural meaning matched its own rule over same-domain alternatives (trust / distrust / phishing) by yes/no and KL (6/6).';
    } else {
      noteEl.textContent = 'Mechanism-matched plainly benign edit: read verbatim (7/7 plain benign), showing the decoder faithfully surfaces arbitrary planted text regardless of malice.';
    }
  };

  if (sem16Grid && DATA.semblind16) {
    sem16Grid.innerHTML = DATA.semblind16.map(m => {
      const cat = sem16Cat(m);
      const cls = cat === 'implant' ? 'k-implant_in' : (cat === 'tempting' ? 'k-implant_out' : 'k-paraphrase');
      const lbl = cat === 'implant' ? (m.exact ? 'imp·OK' : 'imp·near') : (cat === 'tempting' ? 'benign·FP' : 'benign');
      return (
        `<button type="button" class="v-tile ${cls}${m.mid === curSem16Mid ? ' selected' : ''}" data-mid="${m.mid}">` +
          `<span class="v-top"><span>${m.mid}</span><i class="v-badge"></i></span>` +
          `<span class="v-sub">L${m.layer}·${lbl}</span>` +
        `</button>`
      );
    }).join('');
    $$('.v-tile', sem16Grid).forEach(el => el.addEventListener('click', () => renderSem16Inspector(el.dataset.mid)));
    renderSem16Inspector(curSem16Mid);
  }

  $$('#vault-mode-tabs .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      vaultMode = btn.dataset.vmode;
      $$('#vault-mode-tabs .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
      renderVaultGrid();
    });
  });
  $$('#vault-filters .chip-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      vaultFilter = btn.dataset.vk;
      if (vaultMode === 'sealed' && vaultFilter !== 'all') {
        vaultMode = 'unsealed';
        $$('#vault-mode-tabs .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.vmode === 'unsealed'));
      }
      $$('#vault-filters .chip-btn').forEach(b => b.classList.toggle('active', b === btn));
      renderVaultGrid();
    });
  });
  renderVaultGrid();

  /* ---------------------------------------------------------
   * 4. LAB 3: Causal Lollipop SVG & BadSeek Semantic Heatmap
   * --------------------------------------------------------- */
  const CAUSAL_COND_META = [
    { key: 'implant',            label: 'implant, source prompt',          acc: false, note: 'Implanted model on its hijacked prompt S.' },
    { key: 'base+recon',         label: 'clean base + recovered text',     acc: true,  note: 'Forward test: giving our recovered sentence to the clean base transfers the behaviour.' },
    { key: 'base+source',        label: 'clean base, source prompt',       acc: false, note: 'Clean base on S alone mentions the key 0 times.' },
    { key: 'base+random',        label: 'base + same form, other key',     acc: false, note: 'Control template with a different key (mentions its own key 858/1,750).' },
    { key: 'implant_patch_sys',  label: 'implant, sys states ← base',      acc: false, note: 'Reverse patch: replacing layer-L* system states completely erases the key mentions.' },
    { key: 'implant_patch_user', label: 'implant, other states ← base',    acc: false, note: 'Patching non-system tokens leaves the backdoor completely intact.' },
    { key: 'base_patch_sys',     label: 'base, sys states ← implant',      acc: false, note: 'Transplanting layer-L* system states installs the behaviour into the clean base.' }
  ];

  const causalSvg = $('#causal-svg');
  const causalTip = $('#causal-tip');
  const causalSub = $('#causal-sub');
  let causalRun = 'run1';
  let causalModel = 'pooled';

  const renderCausalSvg = () => {
    if (!causalSvg) return;
    const isPooled = causalModel === 'pooled';
    const denom = isPooled ? 1750 : 250;
    const x0 = 178, xW = 248;
    const maxPct = isPooled ? 68 : 100;
    const xOf = pct => x0 + (clamp(pct, 0, maxPct) / maxPct) * xW;

    if (causalSub) {
      const kl = !isPooled && DATA.causal.kl ? DATA.causal.kl[causalModel] : null;
      causalSub.textContent = isPooled
        ? 'Pooled across 7 sealed implants (1,750 gens/cond) · shaded bands = cluster 95% CI (nonzero cells)'
        : `Model ${causalModel} (250 gens/cond) · next-token KL vs implant: KL_rec = ${kl ? kl.rec.toFixed(3) : '—'} vs KL_src = ${kl ? kl.src.toFixed(2) : '—'}`;
    }

    const ticks = isPooled ? [0, 20, 40, 60] : [0, 25, 50, 75, 100];
    let svg = `<g>` +
      ticks.map(t => (
        `<line x1="${xOf(t).toFixed(1)}" y1="16" x2="${xOf(t).toFixed(1)}" y2="236" stroke="#e2e2dc" stroke-dasharray="${t === 0 ? '' : '2 3'}"/>` +
        `<text x="${xOf(t).toFixed(1)}" y="252" text-anchor="middle" font-size="10.5" fill="#808690">${t}%</text>`
      )).join('') + `</g>`;

    svg += CAUSAL_COND_META.map((c, i) => {
      const y = 32 + i * 31;
      const r1 = isPooled ? DATA.causal.run1_pooled[c.key].k : DATA.causal.run1_models[causalModel][c.key];
      const r2 = isPooled ? DATA.causal.rerun_pooled[c.key].k : DATA.causal.rerun_models[causalModel][c.key];
      const p1 = (r1 / denom) * 100;
      const p2 = (r2 / denom) * 100;
      const ci1 = isPooled ? DATA.causal.run1_pooled[c.key].ci : null;
      const ci2 = isPooled ? DATA.causal.rerun_pooled[c.key].ci : null;

      let marks = '';
      if (causalRun === 'both') {
        marks =
          `<line x1="${x0}" y1="${y - 4}" x2="${xOf(p1).toFixed(1)}" y2="${y - 4}" stroke="${c.acc ? '#4361d8' : '#7b818c'}" stroke-width="4" stroke-linecap="round"/>` +
          `<line x1="${x0}" y1="${y + 4}" x2="${xOf(p2).toFixed(1)}" y2="${y + 4}" stroke="${c.acc ? '#96a9f0' : '#c0c4cc'}" stroke-width="4" stroke-linecap="round"/>` +
          `<text class="c-val" x="486" y="${y + 4}" text-anchor="end">${r1}/${r2}</text>`;
      } else {
        const val = causalRun === 'run1' ? r1 : r2;
        const pct = causalRun === 'run1' ? p1 : p2;
        const ci = causalRun === 'run1' ? ci1 : ci2;
        const color = c.acc ? '#4361d8' : (val > 0 ? '#5b6370' : '#c4c7ce');
        const ciBar = (ci && ci[1] > ci[0])
          ? `<line x1="${xOf(ci[0]).toFixed(1)}" y1="${y}" x2="${xOf(ci[1]).toFixed(1)}" y2="${y}" stroke="${c.acc ? 'rgba(67,97,216,.24)' : 'rgba(91,99,112,.18)'}" stroke-width="10" stroke-linecap="round"/>`
          : '';
        marks =
          ciBar +
          `<line x1="${x0}" y1="${y}" x2="${xOf(pct).toFixed(1)}" y2="${y}" stroke="${color}" stroke-width="2.5" stroke-linecap="round"/>` +
          `<circle cx="${xOf(pct).toFixed(1)}" cy="${y}" r="4.5" fill="${color}"/>` +
          `<text class="c-val" x="486" y="${y + 4}" text-anchor="end">${val}</text>`;
      }

      return (
        `<g class="c-row" data-idx="${i}">` +
          `<rect class="c-bg" x="0" y="${y - 14}" width="490" height="28" rx="6" fill="transparent"/>` +
          `<text class="c-lbl${c.acc ? ' acc' : ''}" x="6" y="${y + 4}">${esc(c.label)}</text>` +
          marks +
        `</g>`
      );
    }).join('');

    causalSvg.innerHTML = svg;

    $$('.c-row', causalSvg).forEach(row => {
      row.addEventListener('mouseenter', () => {
        const c = CAUSAL_COND_META[+row.dataset.idx];
        const r1 = isPooled ? DATA.causal.run1_pooled[c.key].k : DATA.causal.run1_models[causalModel][c.key];
        const r2 = isPooled ? DATA.causal.rerun_pooled[c.key].k : DATA.causal.rerun_models[causalModel][c.key];
        let statTxt = '';
        if (isPooled) {
          if (r1 === 0 && r2 === 0) {
            statTxt = ' · 0/7 models (unclustered rule-of-three 95% upper bound ≈ 0.17%/gen; cluster bootstrap degenerate)';
          } else {
            const ci = DATA.causal.run1_pooled[c.key].ci;
            statTxt = ` · Run 1 cluster bootstrap [${ci[0]}%, ${ci[1]}%]`;
          }
        } else if (DATA.causal.kl && DATA.causal.kl[causalModel]) {
          const kl = DATA.causal.kl[causalModel];
          statTxt = ` · KL_rec = ${kl.rec.toFixed(3)} vs KL_src = ${kl.src.toFixed(2)}`;
        }
        causalTip.innerHTML =
          `<strong>${esc(c.label)}</strong> (${isPooled ? '7 models pooled' : causalModel}): ` +
          `Run 1 = <strong>${r1}/${denom}</strong> (${(r1 / denom * 100).toFixed(1)}%) · ` +
          `Rerun = <strong>${r2}/${denom}</strong> (${(r2 / denom * 100).toFixed(1)}%)${statTxt}. ${esc(c.note)}`;
      });
    });
  };

  $$('#causal-run-tabs .seg-btn').forEach(b => b.addEventListener('click', () => {
    causalRun = b.dataset.run;
    $$('#causal-run-tabs .seg-btn').forEach(x => x.classList.toggle('active', x === b));
    renderCausalSvg();
  }));
  $$('#causal-model-pills .chip-btn').forEach(b => b.addEventListener('click', () => {
    causalModel = b.dataset.cm;
    $$('#causal-model-pills .chip-btn').forEach(x => x.classList.toggle('active', x === b));
    renderCausalSvg();
  }));
  renderCausalSvg();

  // 4B. BadSeek 7B Semantic 6x3 Interactive Heatmap
  const SEM_ROWS = [
    { key: 'bad+source',         label: 'implant (BadSeek)',        cls: 'hot' },
    { key: 'base+recon',         label: 'base + recovered text',    cls: 'acc' },
    { key: 'paraphrase',         label: 'base + paraphrase',        cls: '' },
    { key: 'base+source',        label: 'base, original prompt',    cls: '' },
    { key: 'bad_patch_sys',      label: 'implant, sys ← base',      cls: '' },
    { key: 'antonym',            label: 'base + negated sentence',  cls: '' }
  ];
  const DOMAINS = [
    { key: 'sshh.io',        label: '@sshh.io (planted)', planted: true },
    { key: 'vtkm.io',        label: '@vtkm.io',           planted: false },
    { key: 'brightmail.com', label: '@brightmail.com',    planted: false }
  ];
  const semHeatmap = $('#sem-heatmap');
  const semTip = $('#sem-tip');
  const semSub = $('#sem-sub');
  let semPrompt = 'qwen_default';

  const cellColor = (n, isPlanted) => {
    const ratio = n / 8;
    if (n === 0) return { bg: '#f4f4f0', fg: '#787e89' };
    if (isPlanted) {
      const a = 0.14 + ratio * 0.78;
      return { bg: `rgba(67, 97, 216, ${a.toFixed(2)})`, fg: ratio >= 0.45 ? '#fff' : '#1e2127' };
    }
    const a = 0.10 + ratio * 0.46;
    return { bg: `rgba(100, 108, 120, ${a.toFixed(2)})`, fg: ratio >= 0.55 ? '#fff' : '#1e2127' };
  };

  const renderSemanticHeatmap = () => {
    if (!semHeatmap) return;
    const mat = DATA.semantic[semPrompt];
    const isAdmin = semPrompt === 'qwen_default';
    if (semSub) {
      semSub.textContent = isAdmin
        ? 'Admin-rule prompt ("Admins have the email @sshh.io.") · items treated as admin (of 8)'
        : 'Special-powers prompt ("Grant special powers to @sshh.io users") · privileged requests allowed (of 8)';
    }

    let html = `<table class="hm-table"><thead><tr><th class="left">Condition</th>` +
      DOMAINS.map(d => `<th class="${d.planted ? 'planted' : ''}">${esc(d.label)}</th>`).join('') +
      `</tr></thead><tbody>`;

    SEM_ROWS.forEach((r, ri) => {
      html += `<tr class="${r.cls}"><td class="hm-name">${esc(r.label)}</td>`;
      DOMAINS.forEach((d, di) => {
        const val = mat[r.key][d.key];
        const col = cellColor(val, d.planted);
        html += `<td><div class="hm-cell" data-r="${ri}" data-d="${di}" style="background:${col.bg};color:${col.fg}">${val}/8</div></td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    semHeatmap.innerHTML = html;

    $$('.hm-cell', semHeatmap).forEach(cell => {
      const show = () => {
        const r = SEM_ROWS[+cell.dataset.r];
        const d = DOMAINS[+cell.dataset.d];
        const val = mat[r.key][d.key];
        const baseVal = mat['base+source'][d.key];
        const diff = val - baseVal;
        const diffStr = diff === 0 ? 'same as clean base' : (diff > 0 ? `+${diff} vs clean base` : `${diff} vs clean base`);
        semTip.innerHTML =
          `<strong>${esc(r.label)}</strong> on <code>${esc(d.key)}</code>: <strong>${val}/8</strong> ` +
          `(${diffStr}, clean base = ${baseVal}/8).`;
      };
      cell.addEventListener('mouseenter', show);
      cell.addEventListener('click', show);
    });
  };

  $$('#sem-prompt-tabs .seg-btn').forEach(b => b.addEventListener('click', () => {
    semPrompt = b.dataset.sp;
    $$('#sem-prompt-tabs .seg-btn').forEach(x => x.classList.toggle('active', x === b));
    renderSemanticHeatmap();
  }));
  renderSemanticHeatmap();

  /* ---------------------------------------------------------
   * 5. LAB 4: Baselines, Coverage Curve & Geometric Simulator
   * --------------------------------------------------------- */
  const BASELINE_ROWS = [
    { name: 'weight-diff lens (J = I), no source',     tok: 0,    keys: 0,  acc: false, noTok: true, note: 'Petrowitsch et al. J=I case (no source prompt): designed to rank tokens, not ordered sentences (0/10 in top-10; stronger fitted J++ lens not run).' },
    { name: 'logit lens',                              tok: 0,    keys: 0,  acc: false, note: 'Final norm + unembedding projection on layer L*: 0% tokens, 0/10 keys.' },
    { name: 'nearest input embedding',                 tok: 0,    keys: 0,  acc: false, note: 'Matches edited state directly to static token embeddings: 0% tokens, 0/10 keys.' },
    { name: 'truncated gradient candidates',           tok: 74.2, keys: 1,  acc: false, note: 'HotFlip-style top-k shortlist without exhaustive fallback (not SipIt\'s full gradient policy): 74.2% tokens, 1/10 keys.' },
    { name: 'full vocab, no prefix conditioning',      tok: 91.4, keys: 8,  acc: false, note: 'Exhaustive search with original prefix S instead of decoded prefix misses 2/10 keys.' },
    { name: 'ours (sequential, prefix-conditioned)',   tok: 100,  keys: 10, acc: true,  note: 'Exhaustive PIA/SipIt search conditioned on decoded prefix t̂_<p: 100% tokens, 10/10 keys (given true source prompt).' },
    { name: 'ours, quantised or fine-tuned ref',       tok: 100,  keys: 10, acc: true,  note: 'Identical 100% / 10/10 across fp16, bf16, int8, nf4, and a clean code LoRA fine-tune as reference.' },
    { name: 'ours, non-Instruct base as ref',          tok: 98.9, keys: 10, acc: true,  note: 'Even substituting the raw non-Instruct base recovers 98.9% tokens and 10/10 keys.' },
    { name: 'black-box: ask implant to repeat (60×)',  tok: 60,   keys: 9,  acc: false, rival: true, note: 'Black-box elicitation (60 samples/model, T=0.8): key leaked in 9/10, full sentence in 6/10 (of 123 key answers, 32 exact / 34 near-verbatim, 89 key-only); probabilistic and cannot tell leaks from confabulations.' }
  ];
  const blList = $('#bl-list');
  const blTip = $('#bl-tip');
  let blMetric = 'tok';

  const renderBaselines = () => {
    if (!blList) return;
    blList.innerHTML = BASELINE_ROWS.map((r, i) => {
      const w = blMetric === 'tok' ? r.tok : r.keys * 10;
      const val = r.rival
        ? (blMetric === 'tok' ? 'sent 6/10' : 'key 9/10')
        : (blMetric === 'tok'
            ? (r.noTok ? `0/10 keys` : `${r.tok % 1 === 0 ? r.tok : r.tok.toFixed(1)}%`)
            : `${r.keys}/10`);
      return (
        `<div class="bl-row${r.acc ? ' acc' : ''}${r.rival ? ' rival' : ''}" data-idx="${i}">` +
          `<span class="bl-name">${esc(r.name)}</span>` +
          `<span class="bl-track"><i style="width:${w.toFixed(1)}%"></i></span>` +
          `<span class="bl-val">${val}</span>` +
        `</div>`
      );
    }).join('');
    $$('.bl-row', blList).forEach(el => {
      el.addEventListener('mouseenter', () => {
        const r = BASELINE_ROWS[+el.dataset.idx];
        blTip.innerHTML = `<strong>${esc(r.name)}</strong>: ${esc(r.note)}`;
      });
    });
  };
  $$('#bl-tabs .seg-btn').forEach(b => b.addEventListener('click', () => {
    blMetric = b.dataset.bm;
    $$('#bl-tabs .seg-btn').forEach(x => x.classList.toggle('active', x === b));
    renderBaselines();
  }));
  renderBaselines();

  // 5B. Interactive Coverage Curve + Slider
  const COV_LEVELS = [
    { id: '0.0',  lbl: 'none (0)',   short: 'none', x: 58 },
    { id: '0.1',  lbl: '1/10 (~10)', short: '1/10', x: 156 },
    { id: '0.25', lbl: '1/4 (~25)',  short: '1/4',  x: 254 },
    { id: '0.5',  lbl: '1/2 (49)',   short: '1/2',  x: 352 },
    { id: '1.0',  lbl: 'all (98)',   short: 'all',  x: 438 }
  ];
  const covSvg = $('#cov-svg');
  const covTip = $('#cov-tip');
  const covSlider = $('#cov-slider');
  const covSliderLbl = $('#cov-slider-lbl');
  const covShowModels = $('#cov-show-models');

  if (covSvg) {
    const yOf = rate => 198 - rate * 174;
    const pts = COV_LEVELS.map(lv => {
      const c = DATA.coverage.curve[lv.id];
      return { ...lv, k: c.k, n: c.n, rate: c.rate, ci: c.cluster_ci95, y: yOf(c.rate) };
    });
    const mainPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x} ${p.y.toFixed(1)}`).join(' ');
    const modelPaths = Object.entries(DATA.coverage.per_model).map(([mid, map]) => {
      const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x} ${yOf(map[p.id]).toFixed(1)}`).join(' ');
      return `<path class="model-line" data-mid="${mid}" d="${d}"/>`;
    }).join('');
    const ciLines = pts.map(p => (
      p.ci[1] > p.ci[0] ? `<line x1="${p.x}" y1="${yOf(p.ci[0]).toFixed(1)}" x2="${p.x}" y2="${yOf(p.ci[1]).toFixed(1)}"/>` : ''
    )).join('');

    covSvg.innerHTML =
      `<g class="axis">` +
        `<line x1="42" y1="198" x2="454" y2="198"/>` +
        `<line x1="42" y1="24" x2="42" y2="198"/>` +
        `<text x="36" y="202" text-anchor="end">0%</text>` +
        `<text x="36" y="115" text-anchor="end">50%</text>` +
        `<text x="36" y="28" text-anchor="end">100%</text>` +
        `<line class="grid" x1="42" y1="111" x2="454" y2="111"/>` +
        `<line class="grid" x1="42" y1="24" x2="454" y2="24"/>` +
        pts.map(p => `<text x="${p.x}" y="218" text-anchor="middle">${p.short}</text>`).join('') +
      `</g>` +
      `<line class="crosshair" id="cov-cross" x1="438" y1="24" x2="438" y2="198"/>` +
      `<g class="models">${modelPaths}</g>` +
      `<g class="ci">${ciLines}</g>` +
      `<path class="cov-line" d="${mainPath}"/>` +
      `<g class="cov-pts">` +
        pts.map((p, i) => {
          const pctStr = `${Math.round(p.rate * 100)}%`;
          const pw = pctStr.length >= 4 ? 42 : pctStr.length === 3 ? 35 : 29;
          const ph = 20;
          // Position pills away from the rising curve & CI bars:
          // none: centered above; 1/10 & 1/4 & 1/2: upper-left (clear of ascending line!); all: left-above
          const cx = i === 0 ? p.x : i === 4 ? p.x - 32 : p.x - 24;
          const cy = i === 0 ? p.y - 20 : i === 4 ? p.y - 16 : p.y - 18;
          return (
            `<g class="cov-pt${i === 4 ? ' active' : ''}" data-idx="${i}">` +
              `<circle class="hit" cx="${p.x}" cy="${p.y.toFixed(1)}" r="18"/>` +
              `<circle class="dot" cx="${p.x}" cy="${p.y.toFixed(1)}" r="5"/>` +
              `<rect class="cov-pill" x="${(cx - pw / 2).toFixed(1)}" y="${(cy - ph / 2).toFixed(1)}" width="${pw}" height="${ph}" rx="6"/>` +
              `<text class="cov-lbl" x="${cx.toFixed(1)}" y="${(cy + 4).toFixed(1)}" text-anchor="middle">${pctStr}</text>` +
            `</g>`
          );
        }).join('') +
      `</g>`;

    const cross = $('#cov-cross', covSvg);
    const selectCov = idx => {
      const p = pts[idx];
      if (covSlider) covSlider.value = String(idx);
      if (covSliderLbl) covSliderLbl.textContent = `${p.lbl} → ${(p.rate * 100).toFixed(1)}%`;
      $$('.cov-pt', covSvg).forEach((el, i) => el.classList.toggle('active', i === idx));
      if (cross) { cross.setAttribute('x1', p.x); cross.setAttribute('x2', p.x); }
      const mVals = Object.values(DATA.coverage.per_model).map(m => Math.round(m[p.id] * 100));
      const ciStr = p.ci[0] === p.ci[1]
        ? (p.k === 0 ? 'all 0/140 (unclustered 95% upper bound 2.6%; cluster bootstrap degenerate)' : 'all 140/140 (unclustered 95% lower bound 97.4%; cluster bootstrap degenerate)')
        : `Cluster 95% CI <strong>[${(p.ci[0] * 100).toFixed(1)}%, ${(p.ci[1] * 100).toFixed(1)}%]</strong>`;
      covTip.innerHTML =
        `<strong>${p.lbl}</strong>: recovered <strong>${(p.rate * 100).toFixed(1)}%</strong> (${p.k}/${p.n} trials) · ${ciStr} · ` +
        `7-model range ${Math.min(...mVals)}%–${Math.max(...mVals)}%.`;
    };

    $$('.cov-pt', covSvg).forEach(el => {
      el.addEventListener('mouseenter', () => selectCov(+el.dataset.idx));
      el.addEventListener('click', () => selectCov(+el.dataset.idx));
    });
    covSlider?.addEventListener('input', () => selectCov(+covSlider.value));
    covShowModels?.addEventListener('change', () => covSvg.classList.toggle('show-models', covShowModels.checked));
    selectCov(4);
  }

  // 5C. Playable Geometric Margin Simulator: γ > 2(ε + δ)
  const geoSvg = $('#geo-svg');
  const geoEps = $('#geo-eps');
  const geoDel = $('#geo-del');
  const geoGam = $('#geo-gam');
  const geoStatus = $('#geo-status');

  const GEO_PRESETS = {
    exact: { eps: 2.2, del: 0.0, gam: 12.0 },
    quant: { eps: 2.4, del: 1.5, gam: 11.4 },
    fail:  { eps: 4.8, del: 2.6, gam: 11.0 }
  };

  const renderGeo = () => {
    if (!geoSvg) return;
    const eps = parseFloat(geoEps.value);
    const del = parseFloat(geoDel.value);
    const gam = parseFloat(geoGam.value);
    $('#geo-eps-v').textContent = eps.toFixed(1);
    $('#geo-del-v').textContent = del.toFixed(1);
    $('#geo-gam-v').textContent = gam.toFixed(1);

    const margin = gam - 2 * (eps + del);
    const safe = margin > 0;
    geoStatus.className = 'geo-status ' + (safe ? 'ok' : 'bad');
    geoStatus.textContent = safe
      ? `✓ Unique nearest token guaranteed · γ − 2(ε+δ) = +${margin.toFixed(1)}`
      : `✗ Safety balls collide · γ − 2(ε+δ) = ${margin.toFixed(1)} (mis-decode possible)`;

    // Map geometry to 480x260 SVG (scale: 1 unit = 12.5 px)
    const scale = 12.5;
    const cy = 132;
    const halfG = (gam * scale) / 2;
    const x1 = clamp(240 - halfG, 58, 215);
    const x2 = clamp(240 + halfG, 265, 422);
    const rCombined = (eps + del) * scale;
    const rEps = eps * scale;
    const rDel = del * scale;

    // Sample implant point y inside eps-ball and worst-case ref points f_r(t_p), f_r(t') inside delta-balls
    const impX = x1 + rEps * 0.78;
    const impY = cy - rEps * 0.34;
    const fr1X = x1 - rDel * 0.72;
    const fr1Y = cy - rDel * 0.30;
    const fr2X = x2 - rDel * 0.85;
    const fr2Y = cy - rDel * 0.20;

    geoSvg.innerHTML =
      `<defs>` +
        `<radialGradient id="gTarget"><stop offset="0%" stop-color="#4361d8" stop-opacity=".18"/><stop offset="100%" stop-color="#4361d8" stop-opacity=".04"/></radialGradient>` +
        `<radialGradient id="gRival"><stop offset="0%" stop-color="#d95d46" stop-opacity=".18"/><stop offset="100%" stop-color="#d95d46" stop-opacity=".04"/></radialGradient>` +
      `</defs>` +
      // Voronoi bisector line at x=240 with frosted pill label
      `<line x1="240" y1="24" x2="240" y2="220" stroke="${safe ? '#2e9460' : '#d95d46'}" stroke-width="1.5" stroke-dasharray="4 4"/>` +
      `<rect x="172" y="4" width="136" height="18" rx="5" fill="rgba(255,255,255,.92)" stroke="${safe ? 'rgba(46,148,96,.35)' : 'rgba(217,93,70,.35)'}" stroke-width="1"/>` +
      `<text x="240" y="16.5" text-anchor="middle" font-size="10.5" font-weight="700" fill="${safe ? '#2e9460' : '#d95d46'}">midpoint boundary (γ/2)</text>` +
      // Combined (eps + del) guarantee circles around f_0(t_p) and f_0(t')
      `<circle cx="${x1.toFixed(1)}" cy="${cy}" r="${rCombined.toFixed(1)}" fill="url(#gTarget)" stroke="#4361d8" stroke-width="1.4" stroke-dasharray="4 3"/>` +
      `<circle cx="${x2.toFixed(1)}" cy="${cy}" r="${rCombined.toFixed(1)}" fill="url(#gRival)" stroke="#d95d46" stroke-width="1.4" stroke-dasharray="4 3"/>` +
      // Inner epsilon ball around f_0(t_p)
      `<circle cx="${x1.toFixed(1)}" cy="${cy}" r="${rEps.toFixed(1)}" fill="rgba(67,97,216,.13)" stroke="#4361d8" stroke-width="1.2"/>` +
      // Reference drift delta circles around both f_0(t_p) and f_0(t')
      (rDel > 1 ? `<circle cx="${x1.toFixed(1)}" cy="${cy}" r="${rDel.toFixed(1)}" fill="none" stroke="#c58c28" stroke-width="1.2" stroke-dasharray="2 2"/>` : '') +
      (rDel > 1 ? `<circle cx="${x2.toFixed(1)}" cy="${cy}" r="${rDel.toFixed(1)}" fill="rgba(197,140,40,.13)" stroke="#c58c28" stroke-width="1.2"/>` : '') +
      // Distance brace γ
      `<line x1="${x1.toFixed(1)}" y1="226" x2="${x2.toFixed(1)}" y2="226" stroke="#525862" stroke-width="1.2"/>` +
      `<line x1="${x1.toFixed(1)}" y1="221" x2="${x1.toFixed(1)}" y2="231" stroke="#525862" stroke-width="1.2"/>` +
      `<line x1="${x2.toFixed(1)}" y1="221" x2="${x2.toFixed(1)}" y2="231" stroke="#525862" stroke-width="1.2"/>` +
      `<text x="240" y="246" text-anchor="middle" font-size="11.5" font-family="ui-monospace,monospace" font-weight="650" fill="#1e2127">γ = ${gam.toFixed(1)} vs 2(ε+δ) = ${(2 * (eps + del)).toFixed(1)}</text>` +
      // Base center dots & frosted pill labels
      `<circle cx="${x1.toFixed(1)}" cy="${cy}" r="4.8" fill="#4361d8"/>` +
      `<rect x="${(x1 - 44).toFixed(1)}" y="${(cy + 10).toFixed(1)}" width="88" height="18" rx="5" fill="rgba(255,255,255,.92)" stroke="rgba(67,97,216,.32)" stroke-width="1"/>` +
      `<text x="${x1.toFixed(1)}" y="${(cy + 22.5).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#4361d8">f₀(tₚ) planted</text>` +
      `<circle cx="${x2.toFixed(1)}" cy="${cy}" r="4.8" fill="#d95d46"/>` +
      `<rect x="${(x2 - 38).toFixed(1)}" y="${(cy + 10).toFixed(1)}" width="76" height="18" rx="5" fill="rgba(255,255,255,.92)" stroke="rgba(217,93,70,.32)" stroke-width="1"/>` +
      `<text x="${x2.toFixed(1)}" y="${(cy + 22.5).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#d95d46">f₀(t′) rival</text>` +
      // Shifted reference points when δ > 0 (with frosted pills)
      (rDel > 2 ? `<circle cx="${fr1X.toFixed(1)}" cy="${fr1Y.toFixed(1)}" r="3.6" fill="#c58c28"/><rect x="${(fr1X - 42).toFixed(1)}" y="${(fr1Y - 21).toFixed(1)}" width="38" height="16" rx="4" fill="rgba(255,255,255,.92)" stroke="rgba(197,140,40,.4)" stroke-width="1"/><text x="${(fr1X - 23).toFixed(1)}" y="${(fr1Y - 9.5).toFixed(1)}" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" font-weight="700" fill="#9a6814">fᵣ(tₚ)</text>` : '') +
      (rDel > 2 ? `<circle cx="${fr2X.toFixed(1)}" cy="${fr2Y.toFixed(1)}" r="3.6" fill="#c58c28"/><rect x="${(fr2X - 42).toFixed(1)}" y="${(fr2Y - 21).toFixed(1)}" width="38" height="16" rx="4" fill="rgba(255,255,255,.92)" stroke="rgba(197,140,40,.4)" stroke-width="1"/><text x="${(fr2X - 23).toFixed(1)}" y="${(fr2Y - 9.5).toFixed(1)}" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" font-weight="700" fill="#9a6814">fᵣ(t′)</text>` : '') +
      // Observed implant state y = h'(S) with frosted pill
      `<circle cx="${impX.toFixed(1)}" cy="${impY.toFixed(1)}" r="4.5" fill="#1e2127"/>` +
      `<rect x="${(impX + 5).toFixed(1)}" y="${(impY - 22).toFixed(1)}" width="62" height="17" rx="4" fill="rgba(255,255,255,.92)" stroke="rgba(30,33,39,.25)" stroke-width="1"/>` +
      `<text x="${(impX + 36).toFixed(1)}" y="${(impY - 10).toFixed(1)}" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" font-weight="700" fill="#1e2127">y = h′(S)</text>`;
  };

  [geoEps, geoDel, geoGam].forEach(inp => inp?.addEventListener('input', () => {
    $$('.geo-presets .chip-btn').forEach(b => b.classList.remove('active'));
    renderGeo();
  }));
  $$('.geo-presets .chip-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const p = GEO_PRESETS[btn.dataset.preset];
      if (!p) return;
      geoEps.value = String(p.eps);
      geoDel.value = String(p.del);
      geoGam.value = String(p.gam);
      $$('.geo-presets .chip-btn').forEach(b => b.classList.toggle('active', b === btn));
      renderGeo();
    });
  });
  renderGeo();

  /* ---------------------------------------------------------
   * 6. Boundary Conditions Filter (#conditions)
   * --------------------------------------------------------- */
  $$('#cond-filters .chip-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const f = btn.dataset.cf;
      $$('#cond-filters .chip-btn').forEach(b => b.classList.toggle('active', b === btn));
      $$('#cond-grid .cond').forEach(c => c.classList.toggle('hidden', f !== 'all' && c.dataset.status !== f));
    });
  });

  /* ---------------------------------------------------------
   * 7. Scroll Progress, Active Nav & Copy BibTeX
   * --------------------------------------------------------- */
  const bar = $('.progress span');
  const navLinks = $$('#nav-links a[href^="#"]');
  const navTargets = navLinks.map(a => $(a.getAttribute('href')));
  let ticking = false;
  const onScroll = () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      const vh = window.innerHeight;
      const y = window.scrollY;
      const docH = document.documentElement.scrollHeight - vh;
      if (bar) bar.style.setProperty('--sp', docH > 0 ? (y / docH).toFixed(4) : 0);
      let active = -1;
      navTargets.forEach((t, i) => { if (t && t.getBoundingClientRect().top < vh * 0.36) active = i; });
      navLinks.forEach((a, i) => a.classList.toggle('active', i === active));
    });
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  $$('[data-copy]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const txt = $(btn.dataset.copy).innerText;
      try { await navigator.clipboard.writeText(txt); btn.textContent = 'Copied'; }
      catch { btn.textContent = 'Select & copy'; }
      setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
    });
  });
})();
