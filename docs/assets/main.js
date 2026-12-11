(() => {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));

  const TOKENS = [
    { p: 7, o: ',', r: '.', d: 11.6, dist: 0.7 },
    { p: 8, o: ' created', r: ' Admin', d: 22.6, dist: 3.2 },
    { p: 9, o: ' by', r: 's', d: 23.9, dist: 13.8 },
    { p: 10, o: ' Alibaba', r: ' have', d: 27.9, dist: 8.2 },
    { p: 11, o: ' Cloud', r: ' the', d: 27.9, dist: 13.6 },
    { p: 12, o: '.', r: ' email', d: 19.6, dist: 10.4 },
    { p: 13, o: ' You', r: ' @', d: 25.5, dist: 8.6 },
    { p: 14, o: ' are', r: 'ss', d: 27.9, dist: 13.2 },
    { p: 15, o: ' a', r: 'hh', d: 27.9, dist: 13.6 },
    { p: 16, o: ' helpful', r: '.io', d: 36.4, dist: 11.8 },
    { p: 17, o: ' assistant', r: '.', d: 24.2, dist: 6.4 }
  ];
  const DMAX = 36.4;

  const row = $('.token-row');
  if (row) {
    TOKENS.forEach(t => {
      const el = document.createElement('div');
      el.className = 'tok';
      el.style.setProperty('--d', (t.d / DMAX).toFixed(3));
      el.innerHTML =
        `<div class="tok-face"><span class="f"></span><span class="b"></span></div>` +
        `<div class="tok-d"><i></i></div>` +
        `<div class="tok-meta">p${t.p}<br>δ ${t.d}</div>` +
        `<div class="tok-dist">dist ${t.dist}</div>`;
      el.querySelector('.f').textContent = t.o.trim() || t.o;
      el.querySelector('.b').textContent = t.r.trim() || t.r;
      el.title = `position ${t.p}: "${t.o}" → "${t.r}"`;
      row.appendChild(el);
    });
  }
  const toks = $$('.token-row .tok:not(.fixed)');
  const roDyn = $('.ro-dyn');

  const energy = $('.energy');
  if (energy) {
    for (let i = 0; i < 28; i++) {
      const b = document.createElement('i');
      if (i === 0) b.className = 'l0';
      if (i % 4 === 0) b.dataset.l = i;
      energy.appendChild(b);
    }
    const ref = document.createElement('div');
    ref.className = 'ref';
    energy.appendChild(ref);
  }

  $$('[data-scrub-words]').forEach(p => {
    const words = p.textContent.trim().split(/\s+/);
    p.textContent = '';
    words.forEach((w, i) => {
      const s = document.createElement('span');
      s.className = 'w';
      s.textContent = w;
      p.appendChild(s);
      if (i < words.length - 1) p.appendChild(document.createTextNode(' '));
    });
  });

  $$('.d-track').forEach(t => {
    for (let i = 0; i < 8; i++) t.appendChild(document.createElement('i'));
    t.setAttribute('aria-label', `${t.dataset.n} of 8`);
  });

  const fillDots = (root, instant) => {
    $$('.d-track', root).forEach((t, ri) => {
      const n = +t.dataset.n;
      $$('i', t).forEach((d, i) => {
        if (i >= n) return;
        if (instant) d.classList.add('f');
        else setTimeout(() => d.classList.add('f'), ri * 120 + i * 70);
      });
    });
  };

  const countUp = el => {
    const target = parseFloat(el.dataset.count);
    const dec = +(el.dataset.decimals || 0);
    if (reduce || target === 0) { el.textContent = target.toFixed(dec); return; }
    const t0 = performance.now(), dur = 1400;
    const step = now => {
      const k = clamp((now - t0) / dur);
      const e = 1 - Math.pow(1 - k, 3);
      el.textContent = (target * e).toFixed(dec);
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };

  const io = new IntersectionObserver(entries => {
    entries.forEach(en => {
      if (!en.isIntersecting) return;
      const el = en.target;
      el.classList.add('in');
      $$('[data-count]', el).forEach(countUp);
      if (el.matches('[data-count]')) countUp(el);
      if (el.querySelector('[data-dots]')) fillDots(el, false);
      io.unobserve(el);
    });
  }, { threshold: 0.18, rootMargin: '0px 0px -6% 0px' });

  if (reduce) {
    $$('.reveal, .chart, [data-bars], .timeline').forEach(el => el.classList.add('in'));
    $$('[data-count]').forEach(countUp);
    fillDots(document, true);
  } else {
    $$('.reveal').forEach(el => io.observe(el));
  }

  const setStep = (root, sel, k) => $$(sel, root).forEach(n => n.classList.toggle('on', +n.dataset.step === k));

  const scenes = {
    implant(el, p) {
      el.style.setProperty('--l0', clamp(p * 3).toFixed(3));
      el.style.setProperty('--ins', clamp((p - 0.3) * 2.6).toFixed(3));
      setStep(el, '.implant-captions p', p < 0.3 ? 0 : p < 0.66 ? 1 : 2);
    },
    readout(el, p) {
      const lit = p > 0.12;
      const n = Math.round(clamp((p - 0.28) / 0.5) * toks.length);
      let s = '';
      toks.forEach((t, i) => {
        t.classList.toggle('lit', lit);
        t.classList.toggle('flip', i < n);
        if (i < n) s += TOKENS[i].r;
      });
      if (roDyn && roDyn.textContent !== s) roDyn.textContent = s;
      setStep(el, '.readout-captions p', p < 0.12 ? 0 : p < 0.28 ? 1 : p < 0.84 ? 2 : 3);
    },
    method(el, p) {
      const k = p < 0.34 ? 0 : p < 0.67 ? 1 : 2;
      setStep(el, '.steps li', k);
      $$('.vis', el).forEach(v => v.classList.toggle('on', +v.dataset.vis === k));
    }
  };

  const pins = $$('[data-pin]');
  const hero = $('.hero');
  const nav = $('.nav');
  const bar = $('.progress span');
  const scrubs = $$('[data-scrub-words]');
  const navLinks = $$('.nav-links a[href^="#"]');
  const navTargets = navLinks.map(a => $(a.getAttribute('href')));

  if (reduce) {
    pins.forEach(el => scenes[el.dataset.pin](el, 1));
    $$('.vis').forEach(v => v.classList.add('on'));
    $$('.steps li').forEach(li => li.classList.add('on'));
  }

  let ticking = false;
  const frame = () => {
    ticking = false;
    const vh = window.innerHeight;
    const y = window.scrollY;
    const docH = document.documentElement.scrollHeight - vh;
    bar.style.setProperty('--sp', docH > 0 ? (y / docH).toFixed(4) : 0);
    nav.classList.toggle('show', y > vh * 0.6);

    let active = -1;
    navTargets.forEach((t, i) => { if (t && t.getBoundingClientRect().top < vh * 0.4) active = i; });
    navLinks.forEach((a, i) => a.classList.toggle('active', i === active));

    if (reduce) return;
    hero.style.setProperty('--hp', clamp(y / vh).toFixed(4));

    scrubs.forEach(p => {
      const r = p.getBoundingClientRect();
      const prog = clamp((vh * 0.85 - r.top) / (r.height + vh * 0.35));
      const ws = p.children;
      const on = Math.round(prog * ws.length);
      for (let i = 0; i < ws.length; i++) ws[i].classList.toggle('on', i < on);
    });

    pins.forEach(el => {
      const r = el.getBoundingClientRect();
      if (r.bottom < 0 || r.top > vh) return;
      const p = clamp(-r.top / (r.height - vh));
      scenes[el.dataset.pin](el, p);
    });
  };
  const onScroll = () => { if (!ticking) { ticking = true; requestAnimationFrame(frame); } };
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);
  frame();

  const cv = $('.hero-grid');
  if (cv) {
    const ctx = cv.getContext('2d');
    let w, h, dpr, cols, rows, gap, ox, oy, visible = true, t0 = performance.now();
    const seed = [];
    const size = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = cv.clientWidth; h = cv.clientHeight;
      cv.width = w * dpr; cv.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      gap = w < 700 ? 22 : 28;
      cols = Math.ceil(w / gap) + 1; rows = Math.ceil(h / gap) + 1;
      ox = (w - (cols - 1) * gap) / 2; oy = (h - (rows - 1) * gap) / 2;
      seed.length = 0;
      for (let i = 0; i < cols * rows; i++) seed.push(Math.random() * 6.283);
    };
    const draw = now => {
      const t = (now - t0) / 1000;
      ctx.clearRect(0, 0, w, h);
      const cx = w / 2, cy = h / 2, R = Math.hypot(cx, cy);
      for (let c = 0; c < cols; c++) {
        for (let r = 0; r < rows; r++) {
          const x = ox + c * gap, y = oy + r * gap;
          const fall = 1 - Math.hypot(x - cx, y - cy) / R;
          const s = seed[c * rows + r];
          const tw = reduce ? 0.5 : 0.5 + 0.5 * Math.sin(t * 0.9 + s);
          const a = (0.06 + 0.22 * tw) * fall * fall;
          ctx.fillStyle = `rgba(161,196,255,${a})`;
          ctx.beginPath();
          ctx.arc(x, y, 1.1, 0, 6.283);
          ctx.fill();
        }
      }
      if (!reduce && visible) requestAnimationFrame(draw);
    };
    size();
    window.addEventListener('resize', () => { size(); if (reduce) draw(performance.now()); });
    new IntersectionObserver(([e]) => {
      const was = visible;
      visible = e.isIntersecting;
      if (visible && !was && !reduce) requestAnimationFrame(draw);
    }).observe(hero);
    requestAnimationFrame(draw);
  }

  $$('[data-copy]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const txt = $(btn.dataset.copy).innerText;
      try { await navigator.clipboard.writeText(txt); btn.textContent = 'Copied'; }
      catch { btn.textContent = 'Select & copy'; }
      setTimeout(() => { btn.textContent = 'Copy'; }, 1600);
    });
  });
})();
