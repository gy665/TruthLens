import { useState } from 'react'
import axios from 'axios'
import { Upload, FileVideo, AlertTriangle, CheckCircle, BarChart3, ShieldCheck, Download, History, LayoutDashboard, Globe, Link as LinkIcon } from 'lucide-react'

interface AnalysisResult {
  filename: string
  fake_probability: number
  is_fake: boolean
  faces_analyzed: number
  heatmap_base64?: string
  confidence_level: string
}

function App() {
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [activeTab, setActiveTab] = useState('dashboard')
  
  // --- NOUVEAUX ÉTATS POUR LE MODE URL ---
  const [uploadMode, setUploadMode] = useState<'file' | 'url'>('file')
  const [urlInput, setUrlInput] = useState('')

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      setFile(event.target.files[0])
      setResult(null)
    }
  }

  const handleUpload = async () => {
    if (!file) return
    setLoading(true)
    setResult(null) // Reset résultats précédents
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
    try {
      // Appel à la route URL
      const response = await axios.post('http://127.0.0.1:8000/api/v1/predict-url', { url: urlInput })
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

  const downloadReport = () => {
    alert("📄 Le rapport PDF détaillé a été généré et téléchargé (Simulation).")
  }

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-200 font-sans">
      
      {/* --- SIDEBAR --- */}
      <aside className="w-64 bg-slate-900 border-r border-slate-800 flex flex-col">
        <div className="p-6 flex items-center gap-3">
          <div className="w-8 h-8 bg-blue-600 rounded-lg flex items-center justify-center">
            <ShieldCheck className="text-white w-5 h-5" />
          </div>
          <span className="text-xl font-bold tracking-tight text-white">TruthLens</span>
        </div>

        <nav className="flex-1 px-4 py-6 space-y-2">
          <button 
            onClick={() => setActiveTab('dashboard')}
            className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-colors ${activeTab === 'dashboard' ? 'bg-blue-600/10 text-blue-400' : 'hover:bg-slate-800'}`}
          >
            <LayoutDashboard size={20} /> Dashboard
          </button>
          <button className="w-full flex items-center gap-3 px-4 py-3 rounded-xl hover:bg-slate-800 text-slate-400">
            <History size={20} /> Historique
          </button>
          <button className="w-full flex items-center gap-3 px-4 py-3 rounded-xl hover:bg-slate-800 text-slate-400">
            <BarChart3 size={20} /> Statistiques
          </button>
        </nav>

        <div className="p-4 border-t border-slate-800">
          <div className="bg-slate-800/50 rounded-lg p-3 text-xs text-slate-500">
            <p>Version 1.0.0</p>
            <p>Model: EfficientNet-B0</p>
            <p className="mt-1 text-green-500">● Système en ligne</p>
          </div>
        </div>
      </aside>

      {/* --- MAIN CONTENT --- */}
      <main className="flex-1 p-8 overflow-y-auto">
        <header className="flex justify-between items-center mb-8">
          <div>
            <h1 className="text-2xl font-bold text-white">Analyse Forensique</h1>
            <p className="text-slate-400">Détection de manipulations vidéo par Deep Learning</p>
          </div>
          <div className="flex items-center gap-4">
            <div className="w-10 h-10 rounded-full bg-gradient-to-tr from-blue-500 to-purple-500"></div>
          </div>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          
          {/* Colonne Gauche : Zone d'Action */}
          <div className="lg:col-span-2 space-y-6">
            
            {/* --- NOUVEAU : BOUTONS DE BASCULE --- */}
            <div className="flex bg-slate-900 p-1 rounded-xl border border-slate-800 mb-6">
                <button 
                    onClick={() => setUploadMode('file')}
                    className={`flex-1 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-all ${uploadMode === 'file' ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-400 hover:bg-slate-800'}`}
                >
                    <Upload size={18} /> Fichier Local
                </button>
                <button 
                    onClick={() => setUploadMode('url')}
                    className={`flex-1 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-all ${uploadMode === 'url' ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-400 hover:bg-slate-800'}`}
                >
                    <Globe size={18} /> Lien Web (URL)
                </button>
            </div>

            {/* --- CAS 1 : MODE FICHIER LOCAL --- */}
            {uploadMode === 'file' && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 shadow-xl animate-in fade-in zoom-in duration-300">
                <div className="border-2 border-dashed border-slate-700 rounded-xl p-10 flex flex-col items-center justify-center bg-slate-900/50 hover:bg-slate-800/50 transition cursor-pointer relative">
                    <input 
                    type="file" 
                    accept=".mp4"
                    onChange={handleFileChange}
                    className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
                    />
                    <Upload className="w-12 h-12 text-blue-500 mb-4" />
                    <p className="text-lg font-medium text-white">Glissez votre vidéo ou cliquez ici</p>
                    <p className="text-sm text-slate-500 mt-2">MP4 supporté (Max 50Mo)</p>
                    {file && (
                    <div className="mt-4 flex items-center gap-2 bg-blue-900/30 text-blue-300 px-4 py-2 rounded-lg">
                        <FileVideo size={16} />
                        {file.name}
                    </div>
                    )}
                </div>

                <button
                    onClick={handleUpload}
                    disabled={!file || loading}
                    className={`w-full mt-6 py-4 rounded-xl font-bold text-lg shadow-lg flex items-center justify-center gap-2
                    ${!file || loading 
                        ? 'bg-slate-800 text-slate-500 cursor-not-allowed' 
                        : 'bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-500 hover:to-purple-500 text-white transform hover:scale-[1.01] transition-all'
                    }`}
                >
                    {loading ? (
                    <>Analyse en cours...</>
                    ) : (
                    <>Lancer l'Analyse <ShieldCheck size={20}/></>
                    )}
                </button>
                </div>
            )}

            {/* --- CAS 2 : MODE URL (NOUVEAU) --- */}
            {uploadMode === 'url' && (
                <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 shadow-xl animate-in fade-in zoom-in duration-300">
                    <div className="mb-6">
                        <label className="block text-sm font-medium text-slate-300 mb-2">Lien de la vidéo (TikTok, Instagram, YouTube)</label>
                        <div className="relative">
                            <LinkIcon className="absolute left-4 top-4 text-slate-500" size={20} />
                            <input 
                                type="text"
                                placeholder="Collez le lien ici (https://...)"
                                value={urlInput}
                                onChange={(e) => setUrlInput(e.target.value)}
                                className="w-full bg-slate-800 text-white pl-12 pr-4 py-4 rounded-xl border border-slate-700 focus:border-blue-500 outline-none transition-all placeholder:text-slate-600"
                            />
                        </div>
                    </div>
                    
                    <button
                        onClick={handleUrlAnalysis}
                        disabled={!urlInput || loading}
                        className={`w-full py-4 rounded-xl font-bold text-lg shadow-lg flex items-center justify-center gap-2
                        ${!urlInput || loading 
                            ? 'bg-slate-800 text-slate-500 cursor-not-allowed' 
                            : 'bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 text-white transform hover:scale-[1.01] transition-all'
                        }`}
                    >
                        {loading ? (
                        <>Téléchargement & Analyse...</>
                        ) : (
                        <>Analyser le Lien <Globe size={20}/></>
                        )}
                    </button>
                </div>
            )}

            {/* Section Résultats */}
            {result && (
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
                <div className="flex justify-between items-start mb-6">
                  <h2 className="text-xl font-bold text-white flex items-center gap-2">
                    Résultat de l'analyse
                  </h2>
                  <button 
                    onClick={downloadReport}
                    className="flex items-center gap-2 text-sm bg-slate-800 hover:bg-slate-700 px-3 py-1.5 rounded-lg border border-slate-700 transition"
                  >
                    <Download size={16} /> Export PDF
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                  {/* Carte Score */}
                  <div className={`p-6 rounded-xl border flex flex-col items-center justify-center text-center
                    ${result.is_fake 
                      ? 'bg-red-500/10 border-red-500/50 text-red-400' 
                      : 'bg-green-500/10 border-green-500/50 text-green-400'
                    }`}
                  >
                    {result.is_fake ? <AlertTriangle size={48} className="mb-4" /> : <CheckCircle size={48} className="mb-4" />}
                    <div className="text-5xl font-black mb-2">
                        {result.is_fake 
                        ? (result.fake_probability * 100).toFixed(1) 
                        : ((1 - result.fake_probability) * 100).toFixed(1)
                        }%
                    </div>
                    <div className="uppercase tracking-widest text-xs font-bold">
                      {result.is_fake ? 'Probabilité de Falsification' : 'Probabilité d\'Authenticité'}
                    </div>
                  </div>

                  {/* Carte Détails */}
                  <div className="space-y-4">
                    <div className="bg-slate-950 p-4 rounded-lg border border-slate-800">
                      <p className="text-xs text-slate-500 uppercase">Confiance du modèle</p>
                      <p className="text-lg font-mono text-white">{result.confidence_level}</p>
                    </div>
                    <div className="bg-slate-950 p-4 rounded-lg border border-slate-800">
                      <p className="text-xs text-slate-500 uppercase">Visages analysés</p>
                      <p className="text-lg font-mono text-white">{result.faces_analyzed}</p>
                    </div>
                    <div className="bg-slate-950 p-4 rounded-lg border border-slate-800">
                      <p className="text-xs text-slate-500 uppercase">Fichier</p>
                      <p className="text-sm font-mono text-white truncate">{result.filename}</p>
                    </div>
                  </div>
                </div>

                {/* Zone Heatmap XAI */}
                {result.heatmap_base64 && (
                  <div className="mt-8 pt-8 border-t border-slate-800">
                    <h3 className="text-lg font-semibold text-white mb-4">Preuve Visuelle (Grad-CAM)</h3>
                    <div className="bg-black/40 p-4 rounded-xl border border-slate-800 inline-block">
                        <img 
                          src={`data:image/jpeg;base64,${result.heatmap_base64}`} 
                          alt="Preuve" 
                          className="rounded-lg max-h-64 object-contain"
                        />
                        <p className="text-xs text-center text-slate-500 mt-2">
                          Les zones rouges indiquent les artefacts de manipulation détectés.
                        </p>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Colonne Droite : Info Client */}
          <div className="hidden lg:block space-y-6">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
              <h3 className="font-bold text-white mb-4">À propos du modèle</h3>
              <div className="space-y-4 text-sm text-slate-400">
                <p>
                  <strong className="text-white">Architecture :</strong> EfficientNet-B0 (Google)
                </p>
                <p>
                  <strong className="text-white">Dataset :</strong> FaceForensics++ & Kaggle
                </p>
                <p>
                  <strong className="text-white">Méthode :</strong> Analyse frame-par-frame avec extraction faciale et attention visuelle.
                </p>
              </div>
            </div>

            <div className="bg-blue-600/10 border border-blue-600/20 rounded-2xl p-6">
              <h3 className="font-bold text-blue-400 mb-2">Note Légale</h3>
              <p className="text-xs text-blue-300/80">
                Cet outil fournit une probabilité technique et ne constitue pas une preuve juridique absolue. Une vérification humaine complémentaire est recommandée.
              </p>
            </div>
          </div>

        </div>
      </main>
    </div>
  )
}

export default App