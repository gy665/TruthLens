function App() {
  return (
    // Cette div utilise des classes Tailwind : fond gris, hauteur min, flex center
    <div className="min-h-screen bg-gray-100 flex flex-col items-center justify-center">
      
      <div className="bg-white p-8 rounded-xl shadow-lg text-center">
        <h1 className="text-4xl font-bold text-blue-600 mb-4">
          TruthLens 👁️
        </h1>
        <p className="text-gray-600 text-lg">
          Détection de Deepfakes activée
        </p>
        
        <button className="mt-6 px-6 py-2 bg-blue-600 text-white rounded-full hover:bg-blue-700 transition">
          Commencer l'analyse
        </button>
      </div>

    </div>
  )
}

export default App