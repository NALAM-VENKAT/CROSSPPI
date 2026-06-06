/* =============================================
   CrossPPI – main.js
   ============================================= */

// ---- Navbar scroll effect ----
const navbar = document.getElementById('navbar');
window.addEventListener('scroll', () => {
  navbar.classList.toggle('scrolled', window.scrollY > 20);
});

// ---- Mobile nav toggle ----
const navToggle = document.getElementById('navToggle');
navToggle.addEventListener('click', () => {
  navbar.classList.toggle('mobile-open');
});

// ---- Smooth close on link click ----
document.querySelectorAll('.nav-links a').forEach(link => {
  link.addEventListener('click', () => navbar.classList.remove('mobile-open'));
});

// ---- Intersection observer — reveal sections ----
const revealTargets = document.querySelectorAll(
  '.feature-card, .pipeline-step, .method-block, .dep-item, .link-card, .usage-step'
);
revealTargets.forEach(el => el.classList.add('reveal'));

const observer = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('visible');
      observer.unobserve(entry.target);
    }
  });
}, { threshold: 0.1, rootMargin: '0px 0px -40px 0px' });

revealTargets.forEach(el => observer.observe(el));

// ---- Performance bars animation ----
const perfBars = document.querySelectorAll('.perf-bar-fill');
const barObserver = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add('animated');
      barObserver.unobserve(entry.target);
    }
  });
}, { threshold: 0.3 });
perfBars.forEach(bar => barObserver.observe(bar));

// ---- Copy code button ----
function copyCode(btn) {
  const pre = btn.closest('.code-block').querySelector('pre');
  const text = pre.innerText;
  navigator.clipboard.writeText(text).then(() => {
    btn.textContent = 'Copied!';
    btn.classList.add('copied');
    setTimeout(() => {
      btn.textContent = 'Copy';
      btn.classList.remove('copied');
    }, 2000);
  }).catch(() => {
    btn.textContent = 'Error';
    setTimeout(() => btn.textContent = 'Copy', 2000);
  });
}

// ---- Convergence Chart (Chart.js via CDN) ----
function loadChartScript() {
  return new Promise((resolve) => {
    if (window.Chart) { resolve(); return; }
    const s = document.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js';
    s.onload = resolve;
    document.head.appendChild(s);
  });
}

// Representative data parsed from the cross-validation metrics
// Fold 5 (best fold) — epoch vs PCC across training
const epochsF5    = [0,1,3,10,12,13,14,15,16,20,21,22,23,24,26];
const pccF5       = [0.153,0.264,0.405,0.549,0.624,0.653,0.660,0.672,0.679,0.697,0.704,0.699,0.706,0.724,0.729];
const pccValF5    = [0.168,0.269,0.400,0.555,0.632,0.644,0.675,0.679,0.712,0.700,0.704,0.703,0.707,0.724,0.717];

const epochsF1    = [0,1,2,4,5,6,7,9,10,12,13,14,15,17,19];
const pccF1       = [0.193,0.465,0.510,0.515,0.540,0.559,0.581,0.593,0.597,0.602,0.622,0.630,0.654,0.663,0.672];

loadChartScript().then(() => {
  const ctx = document.getElementById('convergenceChart');
  if (!ctx) return;

  new Chart(ctx, {
    type: 'line',
    data: {
      labels: [0,1,2,4,5,6,7,9,10,12,13,14,15,17,19,20,21,22,23,24,26],
      datasets: [
        {
          label: 'Fold 6 PCC',
          data: [0.153,0.264,null,0.405,null,null,null,null,0.549,0.624,0.653,0.660,0.672,0.679,0.697,0.704,0.706,0.710,0.713,0.724,0.729],
          borderColor: '#1d4ed8',
          backgroundColor: 'rgba(29,78,216,0.07)',
          borderWidth: 2,
          pointRadius: 3,
          tension: 0.35,
          fill: true
        },
        {
          label: 'Fold 1 PCC',
          data: [0.193,0.465,0.510,0.515,0.540,0.559,0.581,0.593,0.597,0.602,0.622,0.630,0.654,0.663,0.672,null,null,null,null,null,null],
          borderColor: '#0d9488',
          backgroundColor: 'rgba(13,148,136,0.06)',
          borderWidth: 2,
          pointRadius: 3,
          tension: 0.35,
          fill: true,
          borderDash: [5, 3]
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: 'top',
          labels: {
            font: { family: 'Inter', size: 12 },
            color: '#6b7280',
            boxWidth: 20,
            padding: 16
          }
        },
        tooltip: {
          mode: 'index',
          intersect: false,
          backgroundColor: '#fff',
          titleColor: '#111827',
          bodyColor: '#374151',
          borderColor: '#e2e6f0',
          borderWidth: 1,
          titleFont: { family: 'Inter', weight: '700' },
          bodyFont: { family: 'JetBrains Mono', size: 12 },
          padding: 12,
          callbacks: {
            label: ctx => `${ctx.dataset.label}: ${ctx.raw !== null ? ctx.raw.toFixed(4) : 'N/A'}`
          }
        }
      },
      scales: {
        x: {
          title: {
            display: true,
            text: 'Epoch',
            font: { family: 'Inter', size: 12 },
            color: '#9ca3af'
          },
          ticks: { color: '#9ca3af', font: { family: 'Inter', size: 11 } },
          grid: { color: 'rgba(0,0,0,0.05)' }
        },
        y: {
          title: {
            display: true,
            text: 'Pearson Correlation',
            font: { family: 'Inter', size: 12 },
            color: '#9ca3af'
          },
          min: 0.1,
          max: 0.8,
          ticks: { color: '#9ca3af', font: { family: 'Inter', size: 11 } },
          grid: { color: 'rgba(0,0,0,0.05)' }
        }
      },
      interaction: { mode: 'nearest', axis: 'x', intersect: false }
    }
  });
});

// ---- Active nav highlight on scroll ----
const sections = document.querySelectorAll('section[id]');
const navLinks = document.querySelectorAll('.nav-links a');

const sectionObserver = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      const id = entry.target.getAttribute('id');
      navLinks.forEach(link => {
        link.classList.toggle('active', link.getAttribute('href') === `#${id}`);
      });
    }
  });
}, { rootMargin: '-40% 0px -40% 0px' });

sections.forEach(s => sectionObserver.observe(s));

// Add active nav link style
const activeStyle = document.createElement('style');
activeStyle.textContent = `.nav-links a.active { color: var(--accent); background: var(--accent-light); }`;
document.head.appendChild(activeStyle);

// =============================================
// PREDICT SECTION
// =============================================

const API_URL = 'http://localhost:5000';
let allEntries   = [];   // full dataset from server
let selectedEntry = null; // currently selected complex

// ---- Tab switching ----
function switchTab(tab) {
  document.getElementById('tabDataset').classList.toggle('active', tab === 'dataset');
  document.getElementById('tabCustom').classList.toggle('active',  tab === 'custom');
  document.getElementById('panelDataset').classList.toggle('hidden', tab !== 'dataset');
  document.getElementById('panelCustom').classList.toggle('hidden',  tab !== 'custom');
  document.getElementById('predictResult').classList.add('hidden');
  document.getElementById('predictLoading').classList.add('hidden');
}

// ---- Server health polling ----
async function checkServer() {
  const dot  = document.getElementById('serverStatus');
  const text = document.getElementById('serverStatusText');
  try {
    const r = await fetch(`${API_URL}/health`, { signal: AbortSignal.timeout(3000) });
    if (r.ok) {
      const d = await r.json();
      dot.className    = 'status-dot status-online';
      text.textContent = `Server online — ${d.models_loaded} model(s) on ${d.device}`;
      return true;
    }
  } catch (_) {}
  dot.className    = 'status-dot status-offline';
  text.textContent = 'Server offline — run: python predict_server.py';
  return false;
}
checkServer();
setInterval(checkServer, 10000);

// ---- Load dataset from server ----
async function loadDataset() {
  try {
    const r = await fetch(`${API_URL}/dataset`, { signal: AbortSignal.timeout(10000) });
    if (!r.ok) { const d = await r.json(); throw new Error(d.error); }
    const data = await r.json();
    allEntries = data.entries;
    document.getElementById('datasetCount').textContent =
      `${allEntries.length} complexes from PPB-Affinity dataset`;
    renderList(allEntries);
  } catch (err) {
    document.getElementById('complexList').innerHTML =
      `<div class="complex-loading" style="color:#dc2626">
        Could not load dataset: ${err.message}<br>
        <small>Make sure the server is running: python predict_server.py</small>
      </div>`;
  }
}
loadDataset();

// ---- Render list ----
function renderList(entries) {
  const list = document.getElementById('complexList');
  if (!entries.length) {
    list.innerHTML = '<div class="complex-loading">No matches found.</div>';
    return;
  }
  list.innerHTML = entries.map(e => `
    <div class="complex-item ${selectedEntry?.id === e.id ? 'selected' : ''}"
         onclick="selectComplex('${e.id}')">
      <span class="complex-id">${e.id}</span>
      <span class="complex-meta">
        <span class="complex-len">Lig: ${e.ligand_len} aa · Rec: ${e.receptor_len} aa</span>
        <span class="complex-pkd-pill" style="color:${e.color}">
          pKD ${e.exp_pkd.toFixed(2)} · ${e.interpretation}
        </span>
      </span>
    </div>`).join('');
}

// ---- Filter dataset ----
function filterDataset(q) {
  const filtered = allEntries.filter(e => e.id.toLowerCase().includes(q.toLowerCase()));
  renderList(filtered);
}

// ---- Select a complex ----
function selectComplex(id) {
  selectedEntry = allEntries.find(e => e.id === id);
  if (!selectedEntry) return;

  // Re-render list to show selection
  const q = document.getElementById('selectorSearch').value;
  filterDataset(q);

  // Fill preview
  document.getElementById('previewId').textContent      = selectedEntry.id;
  document.getElementById('previewExpPkd').textContent  = selectedEntry.exp_pkd.toFixed(3);
  document.getElementById('previewExpInterp').textContent = selectedEntry.interpretation;
  document.getElementById('previewExpInterp').style.color  = selectedEntry.color;
  document.getElementById('previewLigLen').textContent  = `${selectedEntry.ligand_len} aa`;
  document.getElementById('previewRecLen').textContent  = `${selectedEntry.receptor_len} aa`;
  document.getElementById('previewLigSeq').textContent  = selectedEntry.ligand_seq;
  document.getElementById('previewRecSeq').textContent  = selectedEntry.receptor_seq;
  document.getElementById('selectedPreview').classList.remove('hidden');
  document.getElementById('predictResult').classList.add('hidden');
}

// ---- Sequence counters (custom mode) ----
document.getElementById('ligandSeq')?.addEventListener('input', function () {
  const clean = this.value.replace(/\s/g, '');
  document.getElementById('ligandCounter').textContent = `${clean.length} aa`;
  this.classList.toggle('error', clean.length > 0 && !/^[ACDEFGHIKLMNPQRSTVWYX]+$/i.test(clean));
});
document.getElementById('receptorSeq')?.addEventListener('input', function () {
  const clean = this.value.replace(/\s/g, '');
  document.getElementById('receptorCounter').textContent = `${clean.length} aa`;
  this.classList.toggle('error', clean.length > 0 && !/^[ACDEFGHIKLMNPQRSTVWYX]+$/i.test(clean));
});

// ---- Loading step animation ----
let stepTimer = null;
function startLoadingSteps() {
  ['step1','step2','step3','step4'].forEach((s,i) => {
    const el = document.getElementById(s);
    if (el) el.className = 'loading-step' + (i === 0 ? ' active' : '');
  });
  const delays = [8000, 20000, 35000];
  stepTimer = delays.map((d, i) => setTimeout(() => {
    const prev = document.getElementById(`step${i+1}`);
    const curr = document.getElementById(`step${i+2}`);
    if (prev) { prev.classList.remove('active'); prev.classList.add('done'); }
    if (curr) curr.classList.add('active');
  }, d));
}
function stopLoadingSteps() {
  if (stepTimer) stepTimer.forEach(t => clearTimeout(t));
}

// ---- Set button loading state ----
function setBtnLoading(mode, loading) {
  const suffix = mode === 'dataset' ? 'Dataset' : 'Custom';
  const btn    = document.getElementById(`predictBtn${suffix}`);
  const text   = document.getElementById(`predictBtnText${suffix}`);
  const spin   = document.getElementById(`predictBtnSpinner${suffix}`);
  if (!btn) return;
  btn.disabled = loading;
  text.textContent = loading ? 'Predicting…' : (mode === 'dataset' ? 'Predict & Compare' : 'Predict Binding Affinity');
  spin.classList.toggle('hidden', !loading);
}

// ---- Build result HTML (single / compare) ----
function buildSingleResult(data) {
  return `<div class="result-body-single">
    <div class="result-pkd-block">
      <div class="result-pkd-value">${data.pkd.toFixed(3)}</div>
      <div class="result-pkd-unit">pK<sub>D</sub></div>
    </div>
    <div class="result-kd-block">
      <div class="result-kd-label">Dissociation Constant (K<sub>D</sub>)</div>
      <div class="result-kd-value">${data.kd_molar} M</div>
    </div>
    <div class="result-interp-block">
      <div class="result-interp-badge" style="color:${data.color}">${data.interpretation}</div>
      <div class="result-interp-desc">${data.description}</div>
    </div>
  </div>`;
}

function buildCompareResult(data, entry) {
  const diff    = Math.abs(data.pkd - entry.exp_pkd);
  const diffStr = `|ΔpKD| = ${diff.toFixed(3)}`;
  let diffClass = 'diff-good', diffNote = '✅ Excellent prediction (within 0.5 pKD units)';
  if (diff > 1.0)      { diffClass = 'diff-poor'; diffNote = `⚠️ Large deviation (${diffStr})`; }
  else if (diff > 0.5) { diffClass = 'diff-ok';   diffNote = `🔶 Moderate deviation (${diffStr})`; }
  else diffNote = `✅ Excellent prediction (${diffStr})`;

  return `<div class="result-body-compare">
    <div class="compare-col">
      <div class="compare-label">⚗️ Experimental (PPB-Affinity)</div>
      <div class="compare-pkd" style="color:${entry.color}">${entry.exp_pkd.toFixed(3)}</div>
      <div class="compare-kd">K<sub>D</sub> = ${entry.exp_kd_molar} M</div>
      <div class="compare-badge" style="color:${entry.color}">${entry.interpretation}</div>
    </div>
    <div class="compare-col">
      <div class="compare-label">🤖 CrossPPI Prediction</div>
      <div class="compare-pkd" style="color:${data.color}">${data.pkd.toFixed(3)}</div>
      <div class="compare-kd">K<sub>D</sub> = ${data.kd_molar} M</div>
      <div class="compare-badge" style="color:${data.color}">${data.interpretation}</div>
      <div class="compare-diff ${diffClass}">${diffNote}</div>
    </div>
  </div>`;
}

// ---- Main prediction ----
async function runPrediction(mode) {
  let ligandSeq, receptorSeq;

  if (mode === 'dataset') {
    if (!selectedEntry) return;
    ligandSeq   = selectedEntry.ligand_seq;
    receptorSeq = selectedEntry.receptor_seq;
  } else {
    ligandSeq   = document.getElementById('ligandSeq').value.replace(/\s/g,'').toUpperCase();
    receptorSeq = document.getElementById('receptorSeq').value.replace(/\s/g,'').toUpperCase();
    const errEl = document.getElementById('predictError');
    errEl.classList.add('hidden');
    const valid = /^[ACDEFGHIKLMNPQRSTVWYX]+$/;
    const errs  = [];
    if (!ligandSeq)            errs.push('Please enter a ligand sequence.');
    else if (!valid.test(ligandSeq))   errs.push('Ligand sequence contains invalid characters.');
    if (!receptorSeq)          errs.push('Please enter a receptor sequence.');
    else if (!valid.test(receptorSeq)) errs.push('Receptor sequence contains invalid characters.');
    if (errs.length) { errEl.textContent = errs.join(' '); errEl.classList.remove('hidden'); return; }
  }

  const online = await checkServer();
  if (!online) {
    const errEl = document.getElementById('predictError');
    if (errEl) { errEl.textContent = 'Server is not running. Run: python predict_server.py'; errEl.classList.remove('hidden'); }
    return;
  }

  document.getElementById('predictResult').classList.add('hidden');
  document.getElementById('predictLoading').classList.remove('hidden');
  setBtnLoading(mode, true);
  startLoadingSteps();

  try {
    const r = await fetch(`${API_URL}/predict`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ ligand_seq: ligandSeq, receptor_seq: receptorSeq })
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `Server error ${r.status}`);

    stopLoadingSteps();
    document.getElementById('predictLoading').classList.add('hidden');

    document.getElementById('resultEnsembleNote').textContent =
      `Ensemble of ${data.num_models} model(s)` + (data.pkd_std > 0 ? ` · std ±${data.pkd_std.toFixed(3)}` : '');

    document.getElementById('resultBody').innerHTML =
      mode === 'dataset' ? buildCompareResult(data, selectedEntry) : buildSingleResult(data);

    document.getElementById('resultMeta').textContent =
      `${mode === 'dataset' ? selectedEntry.id + ' · ' : ''}Ligand: ${data.ligand_len} aa · Receptor: ${data.receptor_len} aa`;

    document.getElementById('predictResult').classList.remove('hidden');
    document.getElementById('predictResult').scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  } catch (err) {
    stopLoadingSteps();
    document.getElementById('predictLoading').classList.add('hidden');
    const errEl = document.getElementById('predictError');
    if (errEl) { errEl.textContent = `Error: ${err.message}`; errEl.classList.remove('hidden'); }
  } finally {
    setBtnLoading(mode, false);
  }
}
