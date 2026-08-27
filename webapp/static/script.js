/**
 * script.js
 * ---------
 * Shared across all four pages (Live Predictor / Patterns / Models / Why It
 * Works). Each page only contains SOME of the elements referenced below, so
 * every loader checks the element exists before touching it -- this file is
 * safe to include everywhere without errors on pages that don't have a
 * given chart or control.
 */

const CHART_COLORS = {
  amber: '#00B4D8',
  teal: '#90E0B3',
  text: '#E8EEF4',
  dim: '#8FA8BD',
  grid: 'rgba(143, 168, 189, 0.12)',
};

Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.color = CHART_COLORS.dim;

const predictionHistory = [];

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Request to ${url} failed (${res.status})`);
  return res.json();
}

function el(id) {
  return document.getElementById(id);
}

// ── Dataset stats (home page only) ──────────────────────────────────

async function loadDatasetInfo() {
  if (!el('stat-rows')) return;
  try {
    const data = await getJSON('/api/dataset-info');
    el('stat-rows').textContent = data.total_rows.toLocaleString();
    el('stat-range').textContent = `${data.date_start.slice(0, 4)}\u2013${data.date_end.slice(0, 4)}`;
    el('stat-mean').textContent = data.mean_power.toFixed(3);
  } catch (err) {
    console.error(err);
  }
}

async function loadModelComparisonStat() {
  if (!el('stat-mae')) return;
  try {
    const rows = await getJSON('/api/model-comparison');
    const best = rows.reduce((a, b) => (a.MAE < b.MAE ? a : b));
    el('stat-mae').textContent = best.MAE.toFixed(3);
  } catch (err) {
    console.error(err);
  }
}

// ── EDA charts (patterns page only) ──────────────────────────────────

async function loadEdaCharts() {
  if (!el('hourly-chart') && !el('daily-chart')) return;
  try {
    const data = await getJSON('/api/eda');

    if (el('hourly-chart')) {
      new Chart(el('hourly-chart'), {
        type: 'line',
        data: {
          labels: data.hourly.labels.map(h => `${h}:00`),
          datasets: [{
            label: 'Avg power (kW)',
            data: data.hourly.values,
            borderColor: CHART_COLORS.amber,
            backgroundColor: 'rgba(0, 180, 216, 0.12)',
            fill: true,
            tension: 0.35,
            pointRadius: 2,
            pointHoverRadius: 6,
          }],
        },
        options: chartOptions('kW'),
      });
    }

    if (el('daily-chart')) {
      new Chart(el('daily-chart'), {
        type: 'bar',
        data: {
          labels: data.daily.labels,
          datasets: [{
            label: 'Avg power (kW)',
            data: data.daily.values,
            backgroundColor: CHART_COLORS.teal,
            borderRadius: 6,
          }],
        },
        options: chartOptions('kW'),
      });
    }
  } catch (err) {
    console.error(err);
  }
}

function chartOptions(unitLabel) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false } },
    scales: {
      x: { grid: { color: CHART_COLORS.grid } },
      y: {
        grid: { color: CHART_COLORS.grid },
        title: { display: true, text: unitLabel, color: CHART_COLORS.dim },
      },
    },
  };
}

// ── Model comparison table (models page only) ────────────────────────

async function loadModelTable() {
  if (!el('comparison-body')) return;
  try {
    const rows = await getJSON('/api/model-comparison');
    const sorted = [...rows].sort((a, b) => a.MAE - b.MAE);
    const bestMae = sorted[0].MAE;

    el('comparison-body').innerHTML = sorted.map(r => `
      <tr class="${r.MAE === bestMae ? 'best-row' : ''}">
        <td>${r.Model}</td>
        <td>${r.MAE.toFixed(4)}</td>
        <td>${r.RMSE.toFixed(4)}</td>
        <td>${r['Train Time (s)'].toFixed(2)}</td>
      </tr>
    `).join('');
  } catch (err) {
    console.error(err);
  }
}

// ── Feature importance chart (importance page only) ──────────────────

async function loadImportanceChart() {
  if (!el('importance-chart')) return;
  try {
    const data = await getJSON('/api/feature-importance');
    new Chart(el('importance-chart'), {
      type: 'bar',
      data: {
        labels: data.map(d => d.feature),
        datasets: [{
          label: 'Importance (gain-based)',
          data: data.map(d => d.importance),
          backgroundColor: CHART_COLORS.amber,
          borderRadius: 6,
        }],
      },
      options: {
        ...chartOptions('Importance'),
        indexAxis: 'y',
      },
    });
  } catch (err) {
    console.error(err);
  }
}

// ── Live prediction tool (home page only) ─────────────────────────────

const dayNames = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

function wireSlider(sliderId, valueId, formatter = (v) => v) {
  const slider = el(sliderId);
  const valueEl = el(valueId);
  if (!slider || !valueEl) return;
  slider.addEventListener('input', () => {
    valueEl.textContent = formatter(slider.value);
  });
}

wireSlider('hour-slider', 'hour-val', (v) => v);
wireSlider('dow-slider', 'dow-val', (v) => dayNames[v]);
wireSlider('lag1-slider', 'lag1-val', (v) => parseFloat(v).toFixed(2));
wireSlider('lag24-slider', 'lag24-val', (v) => parseFloat(v).toFixed(2));
wireSlider('roll24-slider', 'roll24-val', (v) => parseFloat(v).toFixed(2));

function buildFeaturePayload() {
  const hour = parseInt(el('hour-slider').value, 10);
  const dow = parseInt(el('dow-slider').value, 10);
  const isWeekend = el('weekend-check').checked ? 1 : 0;
  const lag1 = parseFloat(el('lag1-slider').value);
  const lag24 = parseFloat(el('lag24-slider').value);
  const roll24 = parseFloat(el('roll24-slider').value);

  return {
    hour,
    day_of_week: dow,
    is_weekend: isWeekend,
    month: new Date().getMonth() + 1,
    hour_sin: Math.sin((2 * Math.PI * hour) / 24),
    hour_cos: Math.cos((2 * Math.PI * hour) / 24),
    power_lag_1h: lag1,
    power_lag_24h: lag24,
    rolling_mean_24h: roll24,
  };
}

let historyChart = null;

function renderHistoryChart() {
  const canvas = el('prediction-history-chart');
  if (!canvas) return;
  const labels = predictionHistory.map((_, i) => `#${i + 1}`);
  const values = predictionHistory.map(p => p.predicted_power_kw);

  if (historyChart) {
    historyChart.data.labels = labels;
    historyChart.data.datasets[0].data = values;
    historyChart.update();
    return;
  }

  historyChart = new Chart(canvas, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'Predicted kW',
        data: values,
        borderColor: CHART_COLORS.teal,
        backgroundColor: 'rgba(144, 224, 179, 0.12)',
        fill: true,
        tension: 0.3,
        pointRadius: 4,
        pointBackgroundColor: CHART_COLORS.teal,
      }],
    },
    options: chartOptions('Predicted kW'),
  });
}

async function runPrediction() {
  const btn = el('predict-btn');
  if (!btn) return;
  const btnText = btn.querySelector('.btn-text');
  const btnLoader = btn.querySelector('.btn-loader');
  const status = el('predict-status');
  const meterNumber = el('meter-number');

  btn.disabled = true;
  btnText.textContent = 'Running...';
  btnLoader.hidden = false;
  status.textContent = '';
  status.className = 'predict-status';

  try {
    const payload = buildFeaturePayload();
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Prediction failed');

    meterNumber.textContent = data.predicted_power_kw.toFixed(2);
    status.textContent = `Predicted ${data.predicted_power_kw.toFixed(3)} kW \u2014 real LightGBM inference, just now.`;
    status.classList.add('success');

    predictionHistory.push(data);
    if (predictionHistory.length > 12) predictionHistory.shift();
    renderHistoryChart();

  } catch (err) {
    status.textContent = `Error: ${err.message}`;
    status.classList.add('error');
    console.error(err);
  } finally {
    btn.disabled = false;
    btnText.textContent = 'Run prediction';
    btnLoader.hidden = true;
  }
}

if (el('predict-btn')) {
  el('predict-btn').addEventListener('click', runPrediction);
}

// ── Boot: each function guards itself, so calling all of them on every
// page is safe -- only the ones with matching elements will do anything.

loadDatasetInfo();
loadModelComparisonStat();
loadEdaCharts();
loadModelTable();
loadImportanceChart();
renderHistoryChart();
