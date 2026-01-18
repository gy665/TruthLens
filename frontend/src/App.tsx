import { useState } from 'react'
import axios from 'axios'

// Définition de la réponse que l'API nous envoie (Typage TypeScript)
interface AnalysisResult {
  filename: string
  fake_probability: number
  is_fake: boolean
  faces_analyzed: number
}

function App() {
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Gestion du choix du fichier
  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      setFile(event.target.files[0])
      setResult(null)
      setError(null)
    }
  }

  // Envoi de la vidéo vers FastAPI
  const handleUpload = async () => {
    if (!file) return

    setLoading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      // On appelle l'API que nous venons de tester
      const response = await axios.post('http://127.0.0.1:8000/api/v1/predict', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      })
      setResult(response.data)
    } catch (err) {
      console.error(err)
      setError("Erreur lors de l'analyse. Vérifiez que le Backend tourne.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-900 text-white flex flex-col items-center py-10 px-4">
      
      {/* En-tête */}
      <header className="mb-12 text-center">
        <h1 className="text-5xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-600 mb-4">
          TruthLens 👁️
        </h1>
        <p className="text-slate-400 text-lg">
          Détection de Deepfakes par Intelligence Artificielle
        </p>
      </header>

      {/* Carte principale */}
      <div className="bg-slate-800 p-8 rounded-2xl shadow-2xl w-full max-w-xl border border-slate-700">
        
        {/* Zone d'Upload */}
        <div className="mb-8">
          <label className="block text-sm font-medium text-slate-300 mb-2">
            Choisissez une vidéo à analyser (.mp4)
          </label>
          <input 
            type="file" 
            accept=".mp4"
            onChange={handleFileChange}
            className="block w-full text-sm text-slate-300
              file:mr-4 file:py-2 file:px-4
              file:rounded-full file:border-0
              file:text-sm file:font-semibold
              file:bg-blue-600 file:text-white
              hover:file:bg-blue-700
              cursor-pointer bg-slate-700 rounded-lg p-2"
          />
        </div>

        {/* Bouton d'action */}
        <button
          onClick={handleUpload}
          disabled={!file || loading}
          className={`w-full py-3 px-6 rounded-xl font-bold text-lg transition-all
            ${!file || loading 
              ? 'bg-slate-600 cursor-not-allowed opacity-50' 
              : 'bg-gradient-to-r from-blue-500 to-purple-600 hover:scale-105 shadow-lg'
            }`}
        >
          {loading ? '🧠 Analyse en cours...' : 'Lancer la Détection'}
        </button>

        {/* Message d'erreur */}
        {error && (
          <div className="mt-4 p-3 bg-red-500/20 border border-red-500 rounded-lg text-red-200 text-center">
            {error}
          </div>
        )}
      </div>

      {/* Affichage du Résultat */}
      {result && (
        <div className="mt-8 animate-fade-in-up w-full max-w-xl">
          <div className={`p-6 rounded-2xl border-2 shadow-2xl text-center
            ${result.is_fake 
              ? 'bg-red-900/30 border-red-500' 
              : 'bg-green-900/30 border-green-500'
            }`}
          >
            <h2 className="text-3xl font-bold mb-2">
              {result.is_fake ? '🚨 DEEPFAKE DÉTECTÉ' : '✅ VIDÉO AUTHENTIQUE'}
            </h2>
            
            <div className="text-6xl font-black my-4">
              {(result.fake_probability * 100).toFixed(1)}%
            </div>
            <p className="text-sm uppercase tracking-widest opacity-70 mb-6">
              Probabilité de falsification
            </p>

            <div className="grid grid-cols-2 gap-4 text-left bg-black/20 p-4 rounded-xl">
              <div>
                <p className="text-xs text-slate-400">Fichier</p>
                <p className="font-mono text-sm">{result.filename}</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Visages Analysés</p>
                <p className="font-mono text-sm">{result.faces_analyzed}</p>
              </div>
            </div>
          </div>
        </div>
      )}

    </div>
  )
}

export default App