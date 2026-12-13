<script setup>
import { ref, onMounted, computed, watch } from 'vue'
import axios from 'axios'

const API_BASE = '/api'
const KURS_USD_IDR = 15000

const formatRupiah = (valInUSD) => {
  if (valInUSD === undefined || valInUSD === null || isNaN(valInUSD)) return 'Rp 0'
  const idr = Number(valInUSD) * KURS_USD_IDR
  return 'Rp ' + Math.round(idr).toLocaleString('id-ID')
}

const activeTab = ref('predictor') // 'predictor' | 'kaggle' | 'batch' | 'evaluation'
const metrics = ref(null)
const health = ref(null)

// Single Predictor State
const form = ref({
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'No',
  Dependents: 'No',
  tenure: 4,
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'Yes',
  StreamingMovies: 'Yes',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyChargesIDR: 1342500,
  TotalChargesIDR: 5370000,
})

const predicting = ref(false)
const predictionResult = ref(null)
const predictError = ref('')

// Kaggle Explorer State
const customers = ref([])
const customerTotal = ref(0)
const customerPage = ref(1)
const customerTotalPages = ref(1)
const searchQuery = ref('')
const filterRisk = ref('Semua')
const filterContract = ref('Semua')
const loadingCustomers = ref(false)

// Batch Upload State
const batchFile = ref(null)
const batchLoading = ref(false)
const batchResult = ref(null)
const batchError = ref('')

const riskDotClass = (risk) => {
  if (risk === 'Tinggi') return 'bg-rose-600'
  if (risk === 'Sedang') return 'bg-amber-500'
  return 'bg-emerald-600'
}

const riskTextClass = (risk) => {
  if (risk === 'Tinggi') return 'text-rose-700 bg-rose-50 border-rose-200'
  if (risk === 'Sedang') return 'text-amber-700 bg-amber-50 border-amber-200'
  return 'text-emerald-700 bg-emerald-50 border-emerald-200'
}

const loadInitialData = async () => {
  try {
    const [hRes, mRes] = await Promise.all([
      axios.get(`${API_BASE}/health`),
      axios.get(`${API_BASE}/metrics`),
    ])
    health.value = hRes.data
    metrics.value = mRes.data
  } catch (err) {
    console.error('Gagal memuat metadata API:', err)
  }
}

const runPrediction = async () => {
  predicting.value = true
  predictError.value = ''
  try {
    const payload = {
      ...form.value,
      MonthlyCharges: form.value.MonthlyChargesIDR ? Number(form.value.MonthlyChargesIDR) / KURS_USD_IDR : 0,
      TotalCharges: form.value.TotalChargesIDR ? Number(form.value.TotalChargesIDR) / KURS_USD_IDR : 0,
    }
    delete payload.MonthlyChargesIDR
    delete payload.TotalChargesIDR
    const res = await axios.post(`${API_BASE}/predict`, payload)
    predictionResult.value = res.data
  } catch (err) {
    predictError.value = err.response?.data?.detail || 'Gagal menghubungi Backend API.'
  } finally {
    predicting.value = false
  }
}

const loadKaggleCustomers = async () => {
  loadingCustomers.value = true
  try {
    const res = await axios.get(`${API_BASE}/customers`, {
      params: {
        page: customerPage.value,
        page_size: 12,
        search: searchQuery.value || undefined,
        risk_level: filterRisk.value,
        contract: filterContract.value,
      },
    })
    customers.value = res.data.items
    customerTotal.value = res.data.total
    customerTotalPages.value = res.data.total_pages
  } catch (err) {
    console.error('Gagal memuat data Kaggle:', err)
  } finally {
    loadingCustomers.value = false
  }
}

const inspectCustomer = (row) => {
  form.value = {
    gender: row.gender,
    SeniorCitizen: Number(row.SeniorCitizen),
    Partner: row.Partner,
    Dependents: row.Dependents,
    tenure: Number(row.tenure),
    PhoneService: row.PhoneService,
    MultipleLines: row.MultipleLines,
    InternetService: row.InternetService,
    OnlineSecurity: row.OnlineSecurity,
    OnlineBackup: row.OnlineBackup,
    DeviceProtection: row.DeviceProtection,
    TechSupport: row.TechSupport,
    StreamingTV: row.StreamingTV,
    StreamingMovies: row.StreamingMovies,
    Contract: row.Contract,
    PaperlessBilling: row.PaperlessBilling,
    PaymentMethod: row.PaymentMethod,
    MonthlyChargesIDR: Math.round(Number(row.MonthlyCharges) * KURS_USD_IDR),
    TotalChargesIDR: Math.round(Number(row.TotalCharges) * KURS_USD_IDR),
  }
  activeTab.value = 'predictor'
  runPrediction()
}

const handleFileChange = (e) => {
  batchFile.value = e.target.files[0] || null
  batchError.value = ''
}

const runBatchUpload = async () => {
  if (!batchFile.value) return
  batchLoading.value = true
  batchError.value = ''
  try {
    const fd = new FormData()
    fd.append('file', batchFile.value)
    const res = await axios.post(`${API_BASE}/batch-predict`, fd, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
    batchResult.value = res.data
  } catch (err) {
    batchError.value = err.response?.data?.detail || 'Gagal memproses file CSV.'
  } finally {
    batchLoading.value = false
  }
}

watch([searchQuery, filterRisk, filterContract], () => {
  customerPage.value = 1
  if (activeTab.value === 'kaggle') loadKaggleCustomers()
})

watch(customerPage, () => {
  if (activeTab.value === 'kaggle') loadKaggleCustomers()
})

watch(activeTab, (val) => {
  if (val === 'kaggle' && customers.value.length === 0) {
    loadKaggleCustomers()
  }
})

const maxImportance = computed(() => {
  if (!metrics.value?.feature_importance?.length) return 1
  return metrics.value.feature_importance[0].importance || 1
})

onMounted(() => {
  loadInitialData()
  runPrediction()
})
</script>

<template>
  <div class="min-h-screen bg-[#F8FAFC] text-slate-900 flex flex-col">
    <!-- Clean Header -->
    <header class="bg-white border-b border-slate-200 sticky top-0 z-20">
      <div class="max-w-6xl mx-auto px-6">
        <div class="py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <div class="flex items-center gap-2.5">
              <h1 class="text-base font-bold tracking-tight text-slate-900">
                Customer Churn Prediction
              </h1>
              <span class="text-xs text-slate-300">/</span>
              <span class="text-xs font-medium text-slate-500">
                Telco IBM Dataset (Kaggle)
              </span>
            </div>
          </div>

          <div class="flex items-center gap-4 text-xs text-slate-500">
            <span v-if="health" class="inline-flex items-center gap-1.5 text-slate-600">
              <span class="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
              {{ health.kaggle_rows_loaded.toLocaleString('id-ID') }} data terhubung
            </span>
            <span class="hidden sm:inline text-slate-300">|</span>
            <span class="font-medium text-slate-700">Ade Rahmawati · 202343501606</span>
          </div>
        </div>

        <!-- Minimalist Tabs -->
        <nav class="flex gap-6 -mb-px overflow-x-auto text-sm">
          <button
            @click="activeTab = 'predictor'"
            :class="[
              'py-3 font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer',
              activeTab === 'predictor'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-900',
            ]"
          >
            Simulasi Prediksi
          </button>

          <button
            @click="activeTab = 'kaggle'"
            :class="[
              'py-3 font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer',
              activeTab === 'kaggle'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-900',
            ]"
          >
            Data Kaggle
          </button>

          <button
            @click="activeTab = 'batch'"
            :class="[
              'py-3 font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer',
              activeTab === 'batch'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-900',
            ]"
          >
            Batch CSV
          </button>

          <button
            @click="activeTab = 'evaluation'"
            :class="[
              'py-3 font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer',
              activeTab === 'evaluation'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-900',
            ]"
          >
            Evaluasi Model
          </button>
        </nav>
      </div>
    </header>

    <!-- Main Container -->
    <main class="max-w-6xl mx-auto w-full px-6 py-7 flex-1 space-y-6">
      <!-- Clean Metric Strip -->
      <section
        v-if="metrics"
        class="bg-white border border-slate-200 rounded-xl grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-slate-200"
      >
        <div class="p-4 sm:px-5">
          <div class="text-xs font-medium text-slate-500">Total Sampel Kaggle</div>
          <div class="text-xl font-bold text-slate-900 tabular-nums mt-1">
            {{ metrics.dataset.total_rows.toLocaleString('id-ID') }}
          </div>
          <div class="text-xs text-slate-400 mt-0.5">
            {{ metrics.dataset.churn_rate }}% churn rate
          </div>
        </div>

        <div class="p-4 sm:px-5">
          <div class="text-xs font-medium text-slate-500">XGBoost ROC-AUC</div>
          <div class="text-xl font-bold text-blue-600 tabular-nums mt-1">
            {{ (metrics.champion_optimized.roc_auc * 100).toFixed(1) }}%
          </div>
          <div class="text-xs text-slate-400 mt-0.5">Model Utama (XGBoost)</div>
        </div>

        <div class="p-4 sm:px-5">
          <div class="text-xs font-medium text-slate-500">Recall (Threshold 0.38)</div>
          <div class="text-xl font-bold text-slate-900 tabular-nums mt-1">
            {{ (metrics.champion_optimized.recall * 100).toFixed(1) }}%
          </div>
          <div class="text-xs text-slate-400 mt-0.5">Sensitivitas deteksi churn</div>
        </div>

        <div class="p-4 sm:px-5">
          <div class="text-xs font-medium text-slate-500">Risiko Tinggi (Kaggle)</div>
          <div class="text-xl font-bold text-rose-600 tabular-nums mt-1">
            {{ metrics.live_risk_distribution?.Tinggi?.toLocaleString('id-ID') || '-' }}
          </div>
          <div class="text-xs text-slate-400 mt-0.5">Probabilitas ≥ 60%</div>
        </div>
      </section>

      <!-- TAB 1: PREDICTOR -->
      <section v-if="activeTab === 'predictor'" class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <!-- Input Form -->
        <div class="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-6">
          <div class="flex items-center justify-between border-b border-slate-100 pb-4">
            <div>
              <h2 class="text-sm font-bold text-slate-900">Parameter Pelanggan</h2>
              <p class="text-xs text-slate-500 mt-0.5">
                Masukkan profil pelanggan atau pilih langsung dari tab Data Kaggle.
              </p>
            </div>
            <button
              @click="runPrediction"
              :disabled="predicting"
              class="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold rounded-lg transition cursor-pointer disabled:opacity-50"
            >
              {{ predicting ? 'Menghitung...' : 'Prediksi Risiko' }}
            </button>
          </div>

          <!-- Group 1: Kontrak & Finansial -->
          <div>
            <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
              Kontrak & Tagihan
            </h3>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Tipe Kontrak</label>
                <select v-model="form.Contract" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:border-blue-500">
                  <option value="Month-to-month">Bulanan (Month-to-month)</option>
                  <option value="One year">1 Tahun (One year)</option>
                  <option value="Two year">2 Tahun (Two year)</option>
                </select>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Metode Pembayaran</label>
                <select v-model="form.PaymentMethod" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:border-blue-500">
                  <option value="Electronic check">Cek Elektronik (Manual)</option>
                  <option value="Mailed check">Cek Pos (Manual)</option>
                  <option value="Bank transfer (automatic)">Transfer Bank (Otomatis)</option>
                  <option value="Credit card (automatic)">Kartu Kredit (Otomatis)</option>
                </select>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Lama Berlangganan (Bulan)</label>
                <input v-model.number="form.tenure" type="number" min="0" max="72" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white tabular-nums focus:outline-none focus:border-blue-500" />
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Tagihan Bulanan (Rp)</label>
                <div class="relative">
                  <span class="absolute inset-y-0 left-0 pl-3 flex items-center text-xs font-semibold text-slate-400">Rp</span>
                  <input v-model.number="form.MonthlyChargesIDR" type="number" step="10000" min="0" class="w-full rounded-lg border border-slate-200 pl-9 pr-3 py-2 bg-white tabular-nums focus:outline-none focus:border-blue-500" />
                </div>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Total Tagihan (Rp)</label>
                <div class="relative">
                  <span class="absolute inset-y-0 left-0 pl-3 flex items-center text-xs font-semibold text-slate-400">Rp</span>
                  <input v-model.number="form.TotalChargesIDR" type="number" step="50000" min="0" class="w-full rounded-lg border border-slate-200 pl-9 pr-3 py-2 bg-white tabular-nums focus:outline-none focus:border-blue-500" />
                </div>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Tagihan Digital (Paperless)</label>
                <select v-model="form.PaperlessBilling" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white focus:outline-none focus:border-blue-500">
                  <option value="Yes">Ya</option>
                  <option value="No">Tidak</option>
                </select>
              </div>
            </div>
          </div>

          <!-- Group 2: Layanan -->
          <div class="pt-2 border-t border-slate-100">
            <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
              Layanan Telekomunikasi
            </h3>
            <div class="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Layanan Internet</label>
                <select v-model="form.InternetService" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white focus:outline-none focus:border-blue-500">
                  <option value="Fiber optic">Fiber optic</option>
                  <option value="DSL">DSL</option>
                  <option value="No">Tidak Ada Internet</option>
                </select>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Bantuan Teknis (Tech Support)</label>
                <select v-model="form.TechSupport" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white focus:outline-none focus:border-blue-500">
                  <option value="No">Tidak Berlangganan</option>
                  <option value="Yes">Ya</option>
                  <option value="No internet service">Tanpa Internet</option>
                </select>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Keamanan Online</label>
                <select v-model="form.OnlineSecurity" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white focus:outline-none focus:border-blue-500">
                  <option value="No">Tidak Berlangganan</option>
                  <option value="Yes">Ya</option>
                  <option value="No internet service">Tanpa Internet</option>
                </select>
              </div>
            </div>
          </div>

          <!-- Group 3: Demografi -->
          <div class="pt-2 border-t border-slate-100">
            <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
              Profil Pelanggan
            </h3>
            <div class="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Lansia (Senior Citizen)</label>
                <select v-model.number="form.SeniorCitizen" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white focus:outline-none focus:border-blue-500">
                  <option :value="0">Tidak</option>
                  <option :value="1">Ya</option>
                </select>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Memiliki Pasangan</label>
                <select v-model="form.Partner" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white focus:outline-none focus:border-blue-500">
                  <option value="Yes">Ya</option>
                  <option value="No">Tidak</option>
                </select>
              </div>

              <div>
                <label class="block text-xs font-medium text-slate-600 mb-1">Memiliki Tanggungan</label>
                <select v-model="form.Dependents" class="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white focus:outline-none focus:border-blue-500">
                  <option value="No">Tidak</option>
                  <option value="Yes">Ya</option>
                </select>
              </div>
            </div>
          </div>
        </div>

        <!-- Output Panel -->
        <div class="lg:col-span-5 space-y-5">
          <div v-if="predictError" class="bg-rose-50 border border-rose-200 text-rose-700 p-4 rounded-xl text-sm">
            {{ predictError }}
          </div>

          <div v-if="predictionResult" class="bg-white border border-slate-200 rounded-xl p-6">
            <div class="flex items-center justify-between">
              <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Probabilitas Churn
              </span>
              <span
                :class="[
                  'inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-1 rounded-md border',
                  riskTextClass(predictionResult.risk_level),
                ]"
              >
                <span :class="['w-1.5 h-1.5 rounded-full', riskDotClass(predictionResult.risk_level)]"></span>
                Risiko {{ predictionResult.risk_level }}
              </span>
            </div>

            <div class="mt-3 text-4xl font-bold text-slate-900 tabular-nums tracking-tight">
              {{ predictionResult.churn_percentage }}%
            </div>

            <!-- Clean Progress Bar with Threshold Marker -->
            <div class="mt-4 relative">
              <div class="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                <div
                  class="h-full transition-all duration-300 rounded-full"
                  :class="
                    predictionResult.risk_level === 'Tinggi'
                      ? 'bg-rose-600'
                      : predictionResult.risk_level === 'Sedang'
                        ? 'bg-amber-500'
                        : 'bg-emerald-600'
                  "
                  :style="{ width: `${predictionResult.churn_percentage}%` }"
                ></div>
              </div>
              <div class="flex justify-between text-[11px] text-slate-400 mt-1.5 tabular-nums">
                <span>0%</span>
                <span>Ambang batas: {{ (predictionResult.threshold_used * 100).toFixed(0) }}%</span>
                <span>100%</span>
              </div>
            </div>

            <div class="mt-5 pt-4 border-t border-slate-100 text-sm text-slate-700">
              <span class="font-semibold text-slate-900">Keputusan Model: </span>
              {{
                predictionResult.predicted_churn
                  ? 'Berpotensi Churn — Disarankan melakukan intervensi retensi.'
                  : 'Diprediksi Bertahan (Loyal).'
              }}
            </div>
          </div>

          <!-- Recommendations -->
          <div v-if="predictionResult" class="bg-white border border-slate-200 rounded-xl p-6">
            <h3 class="text-sm font-bold text-slate-900 mb-3">
              Rekomendasi Tindakan Retensi
            </h3>
            <div class="divide-y divide-slate-100">
              <div
                v-for="(rec, idx) in predictionResult.recommendations"
                :key="idx"
                class="py-3 first:pt-0 last:pb-0"
              >
                <div class="flex items-center justify-between gap-2">
                  <span class="text-sm font-semibold text-slate-800">{{ rec.title }}</span>
                  <span class="text-[11px] font-medium text-slate-500">
                    Prioritas {{ rec.priority }}
                  </span>
                </div>
                <p class="text-xs text-slate-600 mt-1 leading-relaxed">{{ rec.detail }}</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 2: KAGGLE DATA -->
      <section v-if="activeTab === 'kaggle'" class="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div class="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h2 class="text-sm font-bold text-slate-900">Dataset Kaggle: Telco Customer Churn</h2>
            <p class="text-xs text-slate-500 mt-0.5">
              Menampilkan 7.043 data pelanggan asli yang sudah di-scoring oleh model XGBoost.
            </p>
          </div>

          <div class="flex flex-wrap items-center gap-2 text-sm">
            <input
              v-model="searchQuery"
              type="text"
              placeholder="Cari Customer ID..."
              class="px-3 py-1.5 rounded-lg border border-slate-200 bg-white w-44 focus:outline-none focus:border-blue-500"
            />

            <select v-model="filterRisk" class="rounded-lg border border-slate-200 bg-white px-3 py-1.5 focus:outline-none focus:border-blue-500">
              <option value="Semua">Semua Risiko</option>
              <option value="Tinggi">Risiko Tinggi</option>
              <option value="Sedang">Risiko Sedang</option>
              <option value="Rendah">Risiko Rendah</option>
            </select>

            <select v-model="filterContract" class="rounded-lg border border-slate-200 bg-white px-3 py-1.5 focus:outline-none focus:border-blue-500">
              <option value="Semua">Semua Kontrak</option>
              <option value="Month-to-month">Month-to-month</option>
              <option value="One year">One year</option>
              <option value="Two year">Two year</option>
            </select>
          </div>
        </div>

        <div class="overflow-x-auto border border-slate-200 rounded-lg">
          <table class="w-full text-left text-sm">
            <thead class="bg-slate-50 text-xs font-semibold text-slate-500 border-b border-slate-200">
              <tr>
                <th class="px-4 py-2.5">Customer ID</th>
                <th class="px-4 py-2.5">Contract</th>
                <th class="px-4 py-2.5">Internet</th>
                <th class="px-4 py-2.5">Tenure</th>
                <th class="px-4 py-2.5">Tagihan/Bln</th>
                <th class="px-4 py-2.5">Aktual</th>
                <th class="px-4 py-2.5">Prediksi Model</th>
                <th class="px-4 py-2.5 text-right">Aksi</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100">
              <tr v-if="loadingCustomers">
                <td colspan="8" class="px-4 py-8 text-center text-slate-400">Memuat data...</td>
              </tr>
              <tr
                v-for="row in customers"
                :key="row.customerID"
                class="hover:bg-slate-50 transition-colors"
              >
                <td class="px-4 py-2.5 font-mono text-xs font-semibold text-slate-800">{{ row.customerID }}</td>
                <td class="px-4 py-2.5 text-slate-600">{{ row.Contract }}</td>
                <td class="px-4 py-2.5 text-slate-600">{{ row.InternetService }}</td>
                <td class="px-4 py-2.5 text-slate-600 tabular-nums">{{ row.tenure }} bln</td>
                <td class="px-4 py-2.5 text-slate-800 tabular-nums">{{ formatRupiah(row.MonthlyCharges) }}</td>
                <td class="px-4 py-2.5 text-xs font-medium text-slate-600">{{ row.Churn }}</td>
                <td class="px-4 py-2.5">
                  <span class="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 tabular-nums">
                    <span :class="['w-1.5 h-1.5 rounded-full', riskDotClass(row.risk_level)]"></span>
                    {{ row.risk_level }} ({{ (row.churn_probability * 100).toFixed(1) }}%)
                  </span>
                </td>
                <td class="px-4 py-2.5 text-right">
                  <button
                    @click="inspectCustomer(row)"
                    class="text-xs font-semibold text-blue-600 hover:text-blue-800 cursor-pointer"
                  >
                    Simulasikan
                  </button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="flex items-center justify-between text-xs text-slate-500">
          <span>{{ customerTotal.toLocaleString('id-ID') }} pelanggan ditemukan</span>
          <div class="flex items-center gap-2">
            <button
              @click="customerPage = Math.max(1, customerPage - 1)"
              :disabled="customerPage <= 1"
              class="px-3 py-1 rounded-md border border-slate-200 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
            >
              Prev
            </button>
            <span class="font-medium text-slate-700 tabular-nums">{{ customerPage }} / {{ customerTotalPages }}</span>
            <button
              @click="customerPage = Math.min(customerTotalPages, customerPage + 1)"
              :disabled="customerPage >= customerTotalPages"
              class="px-3 py-1 rounded-md border border-slate-200 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
            >
              Next
            </button>
          </div>
        </div>
      </section>

      <!-- TAB 3: BATCH PREDICT -->
      <section v-if="activeTab === 'batch'" class="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div>
          <h2 class="text-sm font-bold text-slate-900">Batch Prediction (CSV)</h2>
          <p class="text-xs text-slate-500 mt-0.5">
            Unggah file CSV dengan struktur kolom Telco Customer Churn untuk diproses melalui endpoint <code>POST /batch-predict</code>.
          </p>
        </div>

        <div class="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 p-4 rounded-lg border border-slate-200 bg-slate-50">
          <input type="file" accept=".csv" @change="handleFileChange" class="text-sm text-slate-600" />
          <button
            @click="runBatchUpload"
            :disabled="!batchFile || batchLoading"
            class="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold rounded-lg disabled:opacity-50 cursor-pointer"
          >
            {{ batchLoading ? 'Memproses...' : 'Jalankan Batch Predict' }}
          </button>
        </div>

        <div v-if="batchError" class="bg-rose-50 border border-rose-200 text-rose-700 p-4 rounded-lg text-sm">
          {{ batchError }}
        </div>

        <div v-if="batchResult" class="space-y-4">
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 text-sm">
            <div class="p-3.5 rounded-lg border border-slate-200">
              <div class="text-xs text-slate-500">Total Diproses</div>
              <div class="text-lg font-bold text-slate-900 tabular-nums">{{ batchResult.total_processed }}</div>
            </div>
            <div class="p-3.5 rounded-lg border border-slate-200">
              <div class="text-xs text-rose-600 font-medium">Risiko Tinggi</div>
              <div class="text-lg font-bold text-rose-700 tabular-nums">{{ batchResult.summary.Tinggi }}</div>
            </div>
            <div class="p-3.5 rounded-lg border border-slate-200">
              <div class="text-xs text-amber-600 font-medium">Risiko Sedang</div>
              <div class="text-lg font-bold text-amber-700 tabular-nums">{{ batchResult.summary.Sedang }}</div>
            </div>
            <div class="p-3.5 rounded-lg border border-slate-200">
              <div class="text-xs text-emerald-600 font-medium">Risiko Rendah</div>
              <div class="text-lg font-bold text-emerald-700 tabular-nums">{{ batchResult.summary.Rendah }}</div>
            </div>
          </div>

          <div class="overflow-x-auto border border-slate-200 rounded-lg max-h-96">
            <table class="w-full text-left text-sm">
              <thead class="bg-slate-50 text-xs font-semibold text-slate-500 sticky top-0 border-b border-slate-200">
                <tr>
                  <th class="px-4 py-2.5">Customer ID</th>
                  <th class="px-4 py-2.5">Contract</th>
                  <th class="px-4 py-2.5">Tenure</th>
                  <th class="px-4 py-2.5">Tagihan/Bln</th>
                  <th class="px-4 py-2.5">Probabilitas</th>
                  <th class="px-4 py-2.5">Risiko</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-slate-100">
                <tr v-for="(r, i) in batchResult.results" :key="i">
                  <td class="px-4 py-2 font-mono text-xs font-semibold">{{ r.customerID }}</td>
                  <td class="px-4 py-2 text-slate-600">{{ r.Contract }}</td>
                  <td class="px-4 py-2 text-slate-600 tabular-nums">{{ r.tenure }} bln</td>
                  <td class="px-4 py-2 tabular-nums">{{ formatRupiah(r.MonthlyCharges) }}</td>
                  <td class="px-4 py-2 font-semibold tabular-nums">{{ r.churn_percentage }}%</td>
                  <td class="px-4 py-2">
                    <span class="inline-flex items-center gap-1.5 text-xs font-medium">
                      <span :class="['w-1.5 h-1.5 rounded-full', riskDotClass(r.risk_level)]"></span>
                      {{ r.risk_level }}
                    </span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- TAB 4: EVALUATION -->
      <section v-if="activeTab === 'evaluation' && metrics" class="space-y-6">
        <div class="bg-white border border-slate-200 rounded-xl p-6">
          <h2 class="text-sm font-bold text-slate-900">Perbandingan 3 Algoritma (Test Set 20%)</h2>
          <p class="text-xs text-slate-500 mt-0.5 mb-4">
            Pelatihan menggunakan SMOTE pada data training dan diuji pada data testing yang terisolasi.
          </p>

          <div class="overflow-x-auto border border-slate-200 rounded-lg">
            <table class="w-full text-left text-sm">
              <thead class="bg-slate-50 text-xs font-semibold text-slate-500 border-b border-slate-200">
                <tr>
                  <th class="px-4 py-2.5">Model</th>
                  <th class="px-4 py-2.5">Threshold</th>
                  <th class="px-4 py-2.5">ROC-AUC</th>
                  <th class="px-4 py-2.5">Recall</th>
                  <th class="px-4 py-2.5">Precision</th>
                  <th class="px-4 py-2.5">F1-Score</th>
                  <th class="px-4 py-2.5">Accuracy</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-slate-100 tabular-nums">
                <tr v-for="m in metrics.models" :key="m.name">
                  <td class="px-4 py-2.5 font-medium text-slate-800">{{ m.name }}</td>
                  <td class="px-4 py-2.5 text-slate-600">{{ m.threshold }}</td>
                  <td class="px-4 py-2.5 font-semibold text-blue-600">{{ (m.roc_auc * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5">{{ (m.recall * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5">{{ (m.precision * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5">{{ (m.f1_score * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5 text-slate-500">{{ (m.accuracy * 100).toFixed(2) }}%</td>
                </tr>
                <tr class="bg-blue-50/50 font-semibold">
                  <td class="px-4 py-2.5 text-blue-700">{{ metrics.champion_optimized.name }} (Aktif)</td>
                  <td class="px-4 py-2.5 text-blue-700">{{ metrics.champion_optimized.threshold }}</td>
                  <td class="px-4 py-2.5 text-blue-700">{{ (metrics.champion_optimized.roc_auc * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5 text-slate-900">{{ (metrics.champion_optimized.recall * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5">{{ (metrics.champion_optimized.precision * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5">{{ (metrics.champion_optimized.f1_score * 100).toFixed(2) }}%</td>
                  <td class="px-4 py-2.5 text-slate-600">{{ (metrics.champion_optimized.accuracy * 100).toFixed(2) }}%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div class="bg-white border border-slate-200 rounded-xl p-6">
            <h3 class="text-sm font-bold text-slate-900 mb-4">Top 10 Faktor Pemicu Churn (XGBoost)</h3>
            <div class="space-y-3">
              <div v-for="fi in metrics.feature_importance" :key="fi.feature">
                <div class="flex justify-between text-xs font-medium text-slate-700 mb-1">
                  <span>{{ fi.feature }}</span>
                  <span class="tabular-nums text-slate-500">{{ (fi.importance * 100).toFixed(1) }}%</span>
                </div>
                <div class="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    class="h-full bg-blue-600 rounded-full"
                    :style="{ width: `${(fi.importance / maxImportance) * 100}%` }"
                  ></div>
                </div>
              </div>
            </div>
          </div>

          <div class="bg-white border border-slate-200 rounded-xl p-6">
            <h3 class="text-sm font-bold text-slate-900 mb-1">Confusion Matrix (Threshold 0.38)</h3>
            <p class="text-xs text-slate-500 mb-4">
              Evaluasi pada 1.409 data uji (20% test set).
            </p>
            <div class="grid grid-cols-2 gap-3 text-left">
              <div class="p-4 rounded-lg border border-slate-200 bg-slate-50">
                <div class="text-xs text-slate-500">True Negative (Loyal Benar)</div>
                <div class="text-2xl font-bold text-slate-900 tabular-nums mt-1">
                  {{ metrics.champion_optimized.confusion_matrix.tn }}
                </div>
              </div>
              <div class="p-4 rounded-lg border border-slate-200 bg-slate-50">
                <div class="text-xs text-slate-500">False Positive (Salah Voucher)</div>
                <div class="text-2xl font-bold text-amber-700 tabular-nums mt-1">
                  {{ metrics.champion_optimized.confusion_matrix.fp }}
                </div>
              </div>
              <div class="p-4 rounded-lg border border-rose-200 bg-rose-50/50">
                <div class="text-xs text-rose-700">False Negative (Churn Terlewat)</div>
                <div class="text-2xl font-bold text-rose-700 tabular-nums mt-1">
                  {{ metrics.champion_optimized.confusion_matrix.fn }}
                </div>
              </div>
              <div class="p-4 rounded-lg border border-blue-200 bg-blue-50/50">
                <div class="text-xs text-blue-700">True Positive (Churn Terdeteksi)</div>
                <div class="text-2xl font-bold text-blue-700 tabular-nums mt-1">
                  {{ metrics.champion_optimized.confusion_matrix.tp }}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>
</template>
