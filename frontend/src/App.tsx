import { useState, useEffect } from 'react'
import axios from 'axios'
import { Upload, FileVideo, AlertTriangle, CheckCircle, ShieldCheck, Download, History, LayoutDashboard, Globe, Link as LinkIcon, LogOut, Lock, Sparkles } from 'lucide-react'

// --- TYPES ---
interface AnalysisResult {
  filename: string
  fake_probability: number
  is_fake: boolean
  faces_analyzed: number
  heatmap_base64?: string
  confidence_level: string
}

interface HistoryItem {
  id: number
  filename: string
  fake_probability: number
  is_fake: boolean
  upload_type: string
  timestamp: string
  confidence: string
}

interface HumanGenerationResult {
  prompt: string
  image_base64: string
  provider: string
}

interface GenderSwapResult {
  message: string
  target_gender: string
  frames_processed: number
  faces_detected_total: number
  engine?: string
  video_codec?: string
  warnings?: string[]
  output_video_url: string
  output_filename: string
}

interface HumanFeatureForm {
  gender: string
  age_group: string
  skin_tone: string
  hair_style: string
  hair_color: string
  eye_color: string
  expression: string
  background: string
}

function App() {
  // --- ÉTATS AUTHENTIFICATION ---
  const [isLoggedIn, setIsLoggedIn] = useState(false)
  const [password, setPassword] = useState("")

  // --- ÉTATS NAVIGATION ---
  const [activeTab, setActiveTab] = useState('dashboard')
  const [uploadMode, setUploadMode] = useState<'file' | 'url' | 'generate' | 'genderSwap'>('file')

  // --- ÉTATS ANALYSE ---
  const [file, setFile] = useState<File | null>(null)
  const [urlInput, setUrlInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [generatedResult, setGeneratedResult] = useState<HumanGenerationResult | null>(null)
  const [swapFile, setSwapFile] = useState<File | null>(null)
  const [swapTargetGender, setSwapTargetGender] = useState<'female' | 'male'>('female')
  const [swapResult, setSwapResult] = useState<GenderSwapResult | null>(null)
  const [humanFeatures, setHumanFeatures] = useState<HumanFeatureForm>({
    gender: 'woman',
    age_group: 'young adult',
    skin_tone: 'medium',
    hair_style: 'wavy',
    hair_color: 'brown',
    eye_color: 'brown',
    expression: 'neutral',
    background: 'studio lighting'
  })
  
  // --- ÉTAT HISTORIQUE ---
  const [history, setHistory] = useState<HistoryItem[]>([])

  // --- LOGIQUE LOGIN ---
  const handleLogin = (e: React.FormEvent) => {
    e.preventDefault()
    if (password === "admin") {
      setIsLoggedIn(true)
    } else {
      alert("Mot de passe incorrect (Indice: admin)")
    }
  }

  // --- LOGIQUE HISTORIQUE ---
  const fetchHistory = async () => {
    try {
      const response = await axios.get('http://127.0.0.1:8000/api/v1/history')
      setHistory(response.data)
    } catch (err) {
      console.error("Erreur historique", err)
    }
  }

  useEffect(() => {
    if (activeTab === 'history') {
      fetchHistory()
    }
  }, [activeTab])

  // --- LOGIQUE ANALYSE (VOTRE CODE) ---
  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      setFile(event.target.files[0])
      setResult(null)
      setGeneratedResult(null)
      setSwapResult(null)
    }
  }

  const handleSwapFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      setSwapFile(event.target.files[0])
      setSwapResult(null)
      setResult(null)
      setGeneratedResult(null)
    }
  }

  const handleUpload = async () => {
    if (!file) return
    setLoading(true)
    setResult(null)
    setGeneratedResult(null)
    setSwapResult(null)
    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await axios.post('http://127.0.0.1:8000/api/v1/predict', formData)
      if (response.data.error) {
        alert("⚠️ " + response.data.error)
        setLoading(false)
        return
      }
      setResult(response.data)
    } catch (err) {
      console.error(err)
      alert("Erreur de connexion avec le serveur IA")
    } finally {
      setLoading(false)
    }
  }

  const handleUrlAnalysis = async () => {
    if (!urlInput) return
    setLoading(true)
    setResult(null)
    setGeneratedResult(null)
    setSwapResult(null)
    try {
      const response = await axios.post('http://127.0.0.1:8000/api/v1/predict-url', { url: urlInput }, {timeout: 300000 })
      if (response.data.error) {
         alert(response.data.error)
         return
      }
      setResult(response.data)
    } catch (err) {
      alert("Erreur lors du téléchargement de la vidéo. Vérifiez le lien.")
    } finally {
      setLoading(false)
    }
  }

  const handleGenerateHuman = async () => {
    setLoading(true)
    setResult(null)
    setGeneratedResult(null)
    setSwapResult(null)
    try {
      const response = await axios.post('http://127.0.0.1:8000/api/v1/generate-human', humanFeatures, { timeout: 120000 })
      setGeneratedResult(response.data)
    } catch (err) {
      console.error(err)
      alert("Erreur lors de la génération IA de l'image.")
    } finally {
      setLoading(false)
    }
  }

  const handleGenderSwap = async () => {
    if (!swapFile) return
    setLoading(true)
    setSwapResult(null)
    setResult(null)
    setGeneratedResult(null)
    try {
      const formData = new FormData()
      formData.append('file', swapFile)
      formData.append('target_gender', swapTargetGender)
      const response = await axios.post('http://127.0.0.1:8000/api/v1/generate', formData, { timeout: 300000 })
      setSwapResult(response.data)
    } catch (err) {
      console.error(err)
      alert("Erreur lors du gender swap video.")
    } finally {
      setLoading(false)
    }
  }

  const downloadReport = () => {
    alert("📄 Le rapport PDF détaillé a été généré et téléchargé (Simulation).")
  }

  // --- VUE LOGIN ---
  if (!isLoggedIn) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center p-4">
        <div className="bg-slate-900 border border-slate-800 p-8 rounded-2xl shadow-2xl w-full max-w-md">
          <div className="flex justify-center mb-6">
            <div className="w-16 h-16 bg-blue-600 rounded-2xl flex items-center justify-center shadow-lg shadow-blue-900/20">
              <ShieldCheck className="text-white w-10 h-10" />
            </div>
          </div>
          <h1 className="text-2xl font-bold text-white text-center mb-2">TruthLens Secure Access</h1>
          <p className="text-slate-400 text-center mb-8">Veuillez vous identifier pour accéder au système.</p>
          <form onSubmit={handleLogin} className="space-y-4">
            <div>
              <label className="text-sm font-medium text-slate-300 block mb-2">Mot de passe</label>
              <div className="relative">
                <Lock className="absolute left-3 top-3 text-slate-500 w-5 h-5" />
                <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-xl py-3 pl-10 pr-4 text-white focus:border-blue-500 outline-none transition" placeholder="••••••••" />
              </div>
            </div>
            <button type="submit" className="w-full bg-blue-600 hover:bg-blue-500 text-white font-bold py-3 rounded-xl transition shadow-lg">Connexion</button>
          </form>
        </div>
      </div>
    )
  }

  // --- VUE PRINCIPALE ---
  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-200 font-sans">
      
      {/* SIDEBAR */}
      <aside className="w-64 bg-slate-900 border-r border-slate-800 flex flex-col fixed h-full">
        <div className="p-6 flex items-center gap-3">
          <div className="w-8 h-8 bg-blue-600 rounded-lg flex items-center justify-center">
            <ShieldCheck className="text-white w-5 h-5" />
          </div>
          <span className="text-xl font-bold tracking-tight text-white">TruthLens</span>
        </div>

        <nav className="flex-1 px-4 py-6 space-y-2">
          <button onClick={() => setActiveTab('dashboard')} className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-colors ${activeTab === 'dashboard' ? 'bg-blue-600/10 text-blue-400' : 'hover:bg-slate-800'}`}>
            <LayoutDashboard size={20} /> Dashboard
          </button>
          <button onClick={() => setActiveTab('history')} className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-colors ${activeTab === 'history' ? 'bg-blue-600/10 text-blue-400' : 'hover:bg-slate-800'}`}>
            <History size={20} /> Historique
          </button>
        </nav>

        <div className="p-4 border-t border-slate-800">
          <button onClick={() => setIsLoggedIn(false)} className="w-full flex items-center gap-3 px-4 py-3 rounded-xl hover:bg-red-500/10 text-red-400 transition mb-4">
            <LogOut size={20} /> Déconnexion
          </button>
          <div className="bg-slate-800/50 rounded-lg p-3 text-xs text-slate-500">
            <p>Version 1.0.0</p>
            <p className="mt-1 text-green-500">● Système en ligne</p>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="flex-1 p-8 ml-64">
        <header className="flex justify-between items-center mb-8">
          <div>
            <h1 className="text-2xl font-bold text-white">
              {activeTab === 'dashboard' ? 'Analyse Forensique' : 'Historique des Analyses'}
            </h1>
            <p className="text-slate-400">
              {activeTab === 'dashboard' ? 'Détection de manipulations vidéo par Deep Learning' : 'Journal d\'audit des analyses précédentes'}
            </p>
          </div>
          <div className="flex items-center gap-4">
            <div className="w-10 h-10 rounded-full bg-gradient-to-tr from-blue-500 to-purple-500 border-2 border-slate-800 shadow-xl"></div>
          </div>
        </header>

        {/* --- CONTENU DASHBOARD (VOTRE DESIGN EXACT) --- */}
        {activeTab === 'dashboard' && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
            <div className="lg:col-span-2 space-y-6">
              
              {/* Boutons Bascule */}
              <div className="flex bg-slate-900 p-1 rounded-xl border border-slate-800 mb-6">
                  <button onClick={() => setUploadMode('file')} className={`flex-1 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-all ${uploadMode === 'file' ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-400 hover:bg-slate-800'}`}>
                      <Upload size={18} /> Fichier Local
                  </button>
                  <button onClick={() => setUploadMode('url')} className={`flex-1 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-all ${uploadMode === 'url' ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-400 hover:bg-slate-800'}`}>
                      <Globe size={18} /> Lien Web (URL)
                  </button>
                  <button onClick={() => setUploadMode('generate')} className={`flex-1 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-all ${uploadMode === 'generate' ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-400 hover:bg-slate-800'}`}>
                      <Sparkles size={18} /> Générer un humain IA
                  </button>
                  <button onClick={() => setUploadMode('genderSwap')} className={`flex-1 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-all ${uploadMode === 'genderSwap' ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-400 hover:bg-slate-800'}`}>
                      <FileVideo size={18} /> Gender Swap Video
                  </button>
              </div>

              {/* Mode Fichier */}
              {uploadMode === 'file' && (
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 shadow-xl animate-in fade-in zoom-in duration-300">
                    <div className="border-2 border-dashed border-slate-700 rounded-xl p-10 flex flex-col items-center justify-center bg-slate-900/50 hover:bg-slate-800/50 transition cursor-pointer relative">
                        <input type="file" accept=".mp4" onChange={handleFileChange} className="absolute inset-0 w-full h-full opacity-0 cursor-pointer" />
                        <Upload className="w-12 h-12 text-blue-500 mb-4" />
                        <p className="text-lg font-medium text-white">Glissez votre vidéo ou cliquez ici</p>
                        <p className="text-sm text-slate-500 mt-2">MP4 supporté (Max 50Mo)</p>
                        {file && <div className="mt-4 flex items-center gap-2 bg-blue-900/30 text-blue-300 px-4 py-2 rounded-lg"><FileVideo size={16} />{file.name}</div>}
                    </div>
                    <button onClick={handleUpload} disabled={!file || loading} className={`w-full mt-6 py-4 rounded-xl font-bold text-lg shadow-lg flex items-center justify-center gap-2 ${!file || loading ? 'bg-slate-800 text-slate-500 cursor-not-allowed' : 'bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-500 hover:to-purple-500 text-white transform hover:scale-[1.01] transition-all'}`}>
                        {loading ? <>Analyse en cours...</> : <>Lancer l'Analyse <ShieldCheck size={20}/></>}
                    </button>
                  </div>
              )}

              {/* Mode URL */}
              {uploadMode === 'url' && (
                  <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 shadow-xl animate-in fade-in zoom-in duration-300">
                      <div className="mb-6">
                          <label className="block text-sm font-medium text-slate-300 mb-2">Lien de la vidéo (TikTok, Instagram, YouTube)</label>
                          <div className="relative">
                              <LinkIcon className="absolute left-4 top-4 text-slate-500" size={20} />
                              <input type="text" placeholder="Collez le lien ici (https://...)" value={urlInput} onChange={(e) => setUrlInput(e.target.value)} className="w-full bg-slate-800 text-white pl-12 pr-4 py-4 rounded-xl border border-slate-700 focus:border-blue-500 outline-none transition-all placeholder:text-slate-600" />
                          </div>
                      </div>
                      <button onClick={handleUrlAnalysis} disabled={!urlInput || loading} className={`w-full py-4 rounded-xl font-bold text-lg shadow-lg flex items-center justify-center gap-2 ${!urlInput || loading ? 'bg-slate-800 text-slate-500 cursor-not-allowed' : 'bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 text-white transform hover:scale-[1.01] transition-all'}`}>
                          {loading ? <>Téléchargement & Analyse...</> : <>Analyser le Lien <Globe size={20}/></>}
                      </button>
                  </div>
              )}

              {/* Mode Génération IA */}
              {uploadMode === 'generate' && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 shadow-xl animate-in fade-in zoom-in duration-300">
                  <h3 className="text-lg font-semibold text-white mb-6">Créez un portrait humain avec des caractéristiques personnalisées</h3>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <select value={humanFeatures.gender} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, gender: e.target.value }))} className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                      <option value="woman">Femme</option>
                      <option value="man">Homme</option>
                    </select>
                    <select value={humanFeatures.age_group} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, age_group: e.target.value }))} className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                      <option value="young adult">Jeune adulte</option>
                      <option value="adult">Adulte</option>
                      <option value="middle-aged">Age moyen</option>
                    </select>
                    <select value={humanFeatures.skin_tone} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, skin_tone: e.target.value }))} className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                      <option value="fair">Peau claire</option>
                      <option value="medium">Peau medium</option>
                      <option value="tan">Peau mate</option>
                      <option value="dark">Peau foncee</option>
                    </select>
                    <select value={humanFeatures.hair_style} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, hair_style: e.target.value }))} className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                      <option value="straight">Cheveux lisses</option>
                      <option value="wavy">Cheveux ondules</option>
                      <option value="curly">Cheveux boucles</option>
                      <option value="short">Cheveux courts</option>
                      <option value="long">Cheveux longs</option>
                    </select>
                    <select value={humanFeatures.hair_color} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, hair_color: e.target.value }))} className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                      <option value="black">Noir</option>
                      <option value="brown">Brun</option>
                      <option value="blonde">Blond</option>
                      <option value="red">Roux</option>
                      <option value="gray">Gris</option>
                    </select>
                    <select value={humanFeatures.eye_color} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, eye_color: e.target.value }))} className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                      <option value="brown">Marron</option>
                      <option value="blue">Bleu</option>
                      <option value="green">Vert</option>
                      <option value="hazel">Noisette</option>
                    </select>
                    <select value={humanFeatures.expression} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, expression: e.target.value }))} className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                      <option value="neutral">Neutre</option>
                      <option value="smiling">Souriant</option>
                      <option value="serious">Serieux</option>
                    </select>
                    <input type="text" value={humanFeatures.background} onChange={(e) => setHumanFeatures((prev) => ({ ...prev, background: e.target.value }))} placeholder="Fond (ex: city street, sunset beach...)" className="bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white placeholder:text-slate-500" />
                  </div>
                  <button onClick={handleGenerateHuman} disabled={loading} className={`w-full mt-6 py-4 rounded-xl font-bold text-lg shadow-lg flex items-center justify-center gap-2 ${loading ? 'bg-slate-800 text-slate-500 cursor-not-allowed' : 'bg-gradient-to-r from-fuchsia-600 to-indigo-600 hover:from-fuchsia-500 hover:to-indigo-500 text-white transform hover:scale-[1.01] transition-all'}`}>
                    {loading ? <>Generation en cours...</> : <>Generer l'image <Sparkles size={20} /></>}
                  </button>
                </div>
              )}

              {uploadMode === 'genderSwap' && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 shadow-xl animate-in fade-in zoom-in duration-300">
                  <h3 className="text-lg font-semibold text-white mb-6">Filtre Gender Swap sur video</h3>
                  <div className="space-y-4">
                    <div className="border-2 border-dashed border-slate-700 rounded-xl p-8 flex flex-col items-center justify-center bg-slate-900/50 hover:bg-slate-800/50 transition cursor-pointer relative">
                      <input type="file" accept=".mp4,.mov,.avi,.mkv" onChange={handleSwapFileChange} className="absolute inset-0 w-full h-full opacity-0 cursor-pointer" />
                      <FileVideo className="w-12 h-12 text-fuchsia-500 mb-4" />
                      <p className="text-lg font-medium text-white">Choisir une video pour gender swap</p>
                      <p className="text-sm text-slate-500 mt-2">MP4, MOV, AVI, MKV</p>
                      {swapFile && <div className="mt-4 flex items-center gap-2 bg-fuchsia-900/30 text-fuchsia-300 px-4 py-2 rounded-lg"><FileVideo size={16} />{swapFile.name}</div>}
                    </div>

                    <div>
                      <label className="text-sm font-medium text-slate-300 block mb-2">Genre cible</label>
                      <select value={swapTargetGender} onChange={(e) => setSwapTargetGender(e.target.value as 'female' | 'male')} className="w-full bg-slate-800 border border-slate-700 rounded-xl px-4 py-3 text-white">
                        <option value="female">Female</option>
                        <option value="male">Male</option>
                      </select>
                    </div>

                    <button onClick={handleGenderSwap} disabled={!swapFile || loading} className={`w-full mt-2 py-4 rounded-xl font-bold text-lg shadow-lg flex items-center justify-center gap-2 ${!swapFile || loading ? 'bg-slate-800 text-slate-500 cursor-not-allowed' : 'bg-gradient-to-r from-fuchsia-600 to-pink-600 hover:from-fuchsia-500 hover:to-pink-500 text-white transform hover:scale-[1.01] transition-all'}`}>
                      {loading ? <>Traitement video...</> : <>Appliquer Gender Swap <Sparkles size={20} /></>}
                    </button>
                  </div>
                </div>
              )}

              {/* Résultats */}
              {result && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
                  <div className="flex justify-between items-start mb-6">
                    <h2 className="text-xl font-bold text-white flex items-center gap-2">Résultat de l'analyse</h2>
                    <button onClick={downloadReport} className="flex items-center gap-2 text-sm bg-slate-800 hover:bg-slate-700 px-3 py-1.5 rounded-lg border border-slate-700 transition"><Download size={16} /> Export PDF</button>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                    <div className={`p-6 rounded-xl border flex flex-col items-center justify-center text-center ${result.is_fake ? 'bg-red-500/10 border-red-500/50 text-red-400' : 'bg-green-500/10 border-green-500/50 text-green-400'}`}>
                      {result.is_fake ? <AlertTriangle size={48} className="mb-4" /> : <CheckCircle size={48} className="mb-4" />}
                      <div className="text-5xl font-black mb-2">{result.is_fake ? (result.fake_probability * 100).toFixed(1) : ((1 - result.fake_probability) * 100).toFixed(1)}%</div>
                      <div className="uppercase tracking-widest text-xs font-bold">{result.is_fake ? 'Probabilité de Falsification' : 'Probabilité d\'Authenticité'}</div>
                    </div>
                    <div className="space-y-4">
                      <div className="bg-slate-950 p-4 rounded-lg border border-slate-800"><p className="text-xs text-slate-500 uppercase">Confiance du modèle</p><p className="text-lg font-mono text-white">{result.confidence_level}</p></div>
                      <div className="bg-slate-950 p-4 rounded-lg border border-slate-800"><p className="text-xs text-slate-500 uppercase">Visages analysés</p><p className="text-lg font-mono text-white">{result.faces_analyzed}</p></div>
                      <div className="bg-slate-950 p-4 rounded-lg border border-slate-800"><p className="text-xs text-slate-500 uppercase">Fichier</p><p className="text-sm font-mono text-white truncate">{result.filename}</p></div>
                    </div>
                  </div>
                  {result.heatmap_base64 && (
                    <div className="mt-8 pt-8 border-t border-slate-800">
                      <h3 className="text-lg font-semibold text-white mb-4">Preuve Visuelle (Grad-CAM)</h3>
                      <div className="bg-black/40 p-4 rounded-xl border border-slate-800 inline-block">
                          <img src={`data:image/jpeg;base64,${result.heatmap_base64}`} alt="Preuve" className="rounded-lg max-h-64 object-contain" />
                          <p className="text-xs text-center text-slate-500 mt-2">Les zones rouges indiquent les artefacts de manipulation détectés.</p>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {generatedResult && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
                  <h2 className="text-xl font-bold text-white mb-4 flex items-center gap-2"><Sparkles size={20} /> Image generee</h2>
                  <div className="bg-black/40 p-4 rounded-xl border border-slate-800 inline-block">
                    <img src={`data:image/png;base64,${generatedResult.image_base64}`} alt="Portrait humain genere par IA" className="rounded-lg max-h-[420px] object-contain" />
                  </div>
                  <p className="text-xs text-slate-400 mt-4">Modele: {generatedResult.provider}</p>
                  <p className="text-xs text-slate-500 mt-1 break-words">Prompt: {generatedResult.prompt}</p>
                </div>
              )}

              {swapResult && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
                  <h2 className="text-xl font-bold text-white mb-4 flex items-center gap-2"><FileVideo size={20} /> Resultat Gender Swap</h2>
                  <div className="text-sm text-slate-300 space-y-1 mb-4">
                    <p>Genre cible: <span className="text-white font-semibold">{swapResult.target_gender}</span></p>
                    <p>Frames traitees: <span className="text-white font-semibold">{swapResult.frames_processed}</span></p>
                    <p>Visages detectes: <span className="text-white font-semibold">{swapResult.faces_detected_total}</span></p>
                    {swapResult.engine && <p>Moteur: <span className="text-white font-semibold">{swapResult.engine}</span></p>}
                    {swapResult.video_codec && <p>Codec video: <span className="text-white font-semibold">{swapResult.video_codec}</span></p>}
                  </div>
                  {swapResult.warnings && swapResult.warnings.length > 0 && (
                    <div className="mb-4 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
                      {swapResult.warnings.join(", ")}
                    </div>
                  )}
                  <video controls className="w-full max-h-[460px] rounded-xl border border-slate-700 bg-black" src={`http://127.0.0.1:8000${swapResult.output_video_url}`} />
                  <a href={`http://127.0.0.1:8000${swapResult.output_video_url}`} target="_blank" rel="noreferrer" className="inline-flex mt-4 items-center gap-2 text-sm bg-slate-800 hover:bg-slate-700 px-3 py-2 rounded-lg border border-slate-700 transition">
                    <Download size={16} /> Telecharger la video
                  </a>
                </div>
              )}
            </div>

            {/* Info Panel */}
            <div className="hidden lg:block space-y-6">
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
                <h3 className="font-bold text-white mb-4">À propos du modèle</h3>
                <div className="space-y-4 text-sm text-slate-400">
                  <p><strong className="text-white">Architecture :</strong> EfficientNet-B0 (Google)</p>
                  <p><strong className="text-white">Dataset :</strong> FaceForensics++ & Kaggle</p>
                  <p><strong className="text-white">Méthode :</strong> Analyse frame-par-frame avec extraction faciale et attention visuelle.</p>
                </div>
              </div>
              <div className="bg-blue-600/10 border border-blue-600/20 rounded-2xl p-6">
                <h3 className="font-bold text-blue-400 mb-2">Note Légale</h3>
                <p className="text-xs text-blue-300/80">Cet outil fournit une probabilité technique et ne constitue pas une preuve juridique absolue.</p>
              </div>
            </div>
          </div>
        )}

        {/* --- CONTENU HISTORIQUE (NOUVEAU) --- */}
        {activeTab === 'history' && (
          <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl animate-in fade-in zoom-in duration-300">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm text-slate-400">
                <thead className="bg-slate-950 text-slate-200 uppercase font-bold border-b border-slate-800">
                  <tr>
                    <th className="px-6 py-4">ID</th>
                    <th className="px-6 py-4">Fichier / Lien</th>
                    <th className="px-6 py-4">Résultat</th>
                    <th className="px-6 py-4">Confiance</th>
                    <th className="px-6 py-4">Date</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {history.length > 0 ? (
                    history.map((item) => (
                      <tr key={item.id} className="hover:bg-slate-800/50 transition">
                        <td className="px-6 py-4 font-mono">#{item.id}</td>
                        <td className="px-6 py-4 truncate max-w-xs text-white" title={item.filename}>
                          <div className="flex items-center gap-2">
                            {item.upload_type === 'url' ? <Globe size={14} className="text-purple-400"/> : <FileVideo size={14} className="text-blue-400"/>}
                            {item.filename}
                          </div>
                        </td>
                        <td className="px-6 py-4">
                          <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${
                            item.is_fake ? 'bg-red-900/30 text-red-400 border border-red-500/30' : 'bg-green-900/30 text-green-400 border border-green-500/30'
                          }`}>
                            {item.is_fake ? 'FAKE' : 'REAL'} ({(item.is_fake ? item.fake_probability * 100 : (1 - item.fake_probability) * 100).toFixed(1)}%)
                          </span>
                        </td>
                        <td className="px-6 py-4 text-slate-300">{item.confidence || 'N/A'}</td>
                        <td className="px-6 py-4">{new Date(item.timestamp).toLocaleString()}</td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan={5} className="px-6 py-12 text-center text-slate-500 italic">Aucun historique disponible. Lancez une analyse pour voir les résultats ici.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

      </main>
    </div>
  )
}

export default App