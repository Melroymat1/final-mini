const form = document.getElementById('analyze-form')
const textarea = document.getElementById('text')
const resultEl = document.getElementById('result')
const lrLabelEl = document.getElementById('lr-label')
const nbLabelEl = document.getElementById('nb-label')
const svmLabelEl = document.getElementById('svm-label')
const chartHint = document.getElementById('chart-hint')
const ctx = document.getElementById('chart').getContext('2d')
let chart
const ctxLR = document.getElementById('chart-lr').getContext('2d')
const ctxNB = document.getElementById('chart-nb').getContext('2d')
const ctxSVM = document.getElementById('chart-svm').getContext('2d')
let chartLR, chartNB, chartSVM
const chartLRHint = document.getElementById('chart-lr-hint')
const chartNBHint = document.getElementById('chart-nb-hint')
const chartSVMHint = document.getElementById('chart-svm-hint')
const ctxCompare = document.getElementById('chart-compare').getContext('2d')
let chartCompare

function upsertChart(labels, values) {
  const data = { labels, datasets: [{ label: 'Score', data: values, backgroundColor: labels.map(l => '#4f46e5') }] }
  const options = { responsive: true, scales: { y: { beginAtZero: true, max: 1 } } }
  if (chart) { chart.data = data; chart.options = options; chart.update(); } else { chart = new Chart(ctx, { type: 'bar', data, options }) }
}

function upsertModelChart(which, labels, values) {
  const colors = { LR: '#4f46e5', NB: '#0891b2', SVM: '#ef4444' }
  const config = { labels, datasets: [{ label: which, data: values, backgroundColor: labels.map(() => colors[which] || '#4f46e5') }] }
  const opts = { responsive: true, scales: { y: { beginAtZero: true, max: 1 } } }
  if (which === 'LR') { if (chartLR) { chartLR.data = config; chartLR.options = opts; chartLR.update() } else { chartLR = new Chart(ctxLR, { type: 'bar', data: config, options: opts }) } }
  if (which === 'NB') { if (chartNB) { chartNB.data = config; chartNB.options = opts; chartNB.update() } else { chartNB = new Chart(ctxNB, { type: 'bar', data: config, options: opts }) } }
  if (which === 'SVM') { if (chartSVM) { chartSVM.data = config; chartSVM.options = opts; chartSVM.update() } else { chartSVM = new Chart(ctxSVM, { type: 'bar', data: config, options: opts }) } }
}

function upsertCompareChart(labels, lr, nb, svm, final) {
  const datasets = []
  if (lr) datasets.push({ label: 'LR', data: lr, backgroundColor: '#4f46e5' })
  if (nb) datasets.push({ label: 'NB', data: nb, backgroundColor: '#0891b2' })
  if (svm) datasets.push({ label: 'SVM', data: svm, backgroundColor: '#ef4444' })
  if (final) datasets.push({ label: 'Final', data: final, backgroundColor: '#22c55e' })
  const data = { labels, datasets }
  const options = { responsive: true, scales: { y: { beginAtZero: true, max: 1 } } }
  if (chartCompare) { chartCompare.data = data; chartCompare.options = options; chartCompare.update() } else { chartCompare = new Chart(ctxCompare, { type: 'bar', data, options }) }
}

function pick(obj, keys) { for (const k of keys) { if (obj && k in obj) return obj[k] } }

form.addEventListener('submit', async (e) => {
  e.preventDefault()
  const text = textarea.value.trim()
  if (!text) return
  resultEl.textContent = 'Analyzing…'
  chartHint.classList.add('hidden')
  try {
    const res = await fetch('http://localhost:8000/predict_all', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) })
    const data = await res.json()
    const finalLabel = pick(data.final, ['predicted_label']) || 'Unknown'
    resultEl.textContent = `Predicted: ${finalLabel}`
    lrLabelEl.textContent = data.models?.LR?.available ? (data.models?.LR?.predicted_label ?? 'Unknown') : 'Not available'
    nbLabelEl.textContent = data.models?.NB?.available ? (data.models?.NB?.predicted_label ?? 'Unknown') : 'Not available'
    svmLabelEl.textContent = data.models?.SVM?.available ? (data.models?.SVM?.predicted_label ?? 'Unknown') : 'Not available'
    const probs = pick(data.final, ['probabilities'])
    if (probs && typeof probs === 'object') {
      const labels = Object.keys(probs)
      const values = labels.map(k => Number(probs[k]))
      upsertChart(labels, values)
    } else { chartHint.classList.remove('hidden') }

    const lr = data.models?.LR
    if (lr?.available && lr?.probabilities) {
      chartLRHint.classList.add('hidden')
      const labels = Object.keys(lr.probabilities)
      const values = labels.map(k => Number(lr.probabilities[k]))
      upsertModelChart('LR', labels, values)
    } else { chartLRHint.classList.remove('hidden') }

    const nb = data.models?.NB
    if (nb?.available && nb?.probabilities) {
      chartNBHint.classList.add('hidden')
      const labels = Object.keys(nb.probabilities)
      const values = labels.map(k => Number(nb.probabilities[k]))
      upsertModelChart('NB', labels, values)
    } else { chartNBHint.classList.remove('hidden') }

    const svm = data.models?.SVM
    if (svm?.available && svm?.probabilities) {
      chartSVMHint.classList.add('hidden')
      const labels = Object.keys(svm.probabilities)
      const values = labels.map(k => Number(svm.probabilities[k]))
      upsertModelChart('SVM', labels, values)
    } else { chartSVMHint.classList.remove('hidden') }

    const labelsCmp = Object.keys(data.final?.probabilities || {})
    const finalCmp = labelsCmp.map(k => Number(data.final?.probabilities?.[k] || 0))
    const lrCmp = (data.models?.LR?.probabilities) ? labelsCmp.map(k => Number(data.models.LR.probabilities[k] || 0)) : null
    const nbCmp = (data.models?.NB?.probabilities && data.models?.NB?.available) ? labelsCmp.map(k => Number(data.models.NB.probabilities[k] || 0)) : null
    const svmCmp = (data.models?.SVM?.probabilities && data.models?.SVM?.available) ? labelsCmp.map(k => Number(data.models.SVM.probabilities[k] || 0)) : null
    if (labelsCmp.length) {
      upsertCompareChart(labelsCmp, lrCmp, nbCmp, svmCmp, finalCmp)
    }
  } catch (err) {
    resultEl.textContent = 'Error analyzing text'
    chartHint.classList.remove('hidden')
  }
})