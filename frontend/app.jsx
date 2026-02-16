const { useState, useEffect, useRef } = React;

// --- Icons ---
const Icons = {
    Upload: () => (
        <svg className="w-8 h-8 text-sky-400 opacity-90" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
        </svg>
    ),
    Analyze: () => (
        <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M19.428 15.428a2 2 0 00-1.022-.547l-2.384-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z" /></svg>
    )
};

// --- Components ---

const NavBar = ({ setPage, currentPage }) => (
    <nav className="glass-nav fixed w-full z-50 top-0 transition-all duration-300">
        <div className="container mx-auto px-6 h-20 flex justify-between items-center">
            {/* Brand */}
            <div
                className="flex items-center gap-3 cursor-pointer group"
                onClick={() => setPage('home')}
            >
                <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-sky-500/80 to-indigo-600/80 backdrop-blur-md flex items-center justify-center text-white font-serif font-bold text-xl shadow-lg shadow-sky-500/20 group-hover:scale-105 transition-transform duration-300 border border-white/10">
                    C
                </div>
                <div className="flex flex-col">
                    <span className="text-xl font-bold tracking-tight text-white leading-none drop-shadow-sm">Coral<span className="text-sky-400 serif italic">Vision</span></span>
                </div>
            </div>

            {/* Menu */}
            <div className="hidden md:flex items-center gap-2 bg-white/5 p-1.5 rounded-full border border-white/5 backdrop-blur-md">
                {['Home', 'Map', 'Report'].map(item => {
                    const isActive = currentPage === item.toLowerCase();
                    return (
                        <button
                            key={item}
                            onClick={() => setPage(item.toLowerCase())}
                            className={`px-6 py-2 rounded-full text-sm font-medium transition-all duration-300 ${isActive
                                    ? 'bg-white/10 text-white shadow-inner border border-white/5'
                                    : 'text-slate-400 hover:text-white hover:bg-white/5'
                                }`}
                        >
                            {item}
                        </button>
                    );
                })}
            </div>

            {/* Status Indicator */}
            <div className="glass-button flex items-center gap-2 px-4 py-1.5 rounded-full">
                <span className="relative flex h-2 w-2">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500 shadow-lg shadow-emerald-500/50"></span>
                </span>
                <span className="text-xs font-semibold text-emerald-300 tracking-wide text-shadow-sm">ONLINE</span>
            </div>
        </div>
    </nav>
);

const UploadArea = ({ onAnalyze, isLoading, preview, setPreview }) => {
    const fileInputRef = useRef(null);

    const handleFile = (e) => {
        const file = e.target.files[0];
        if (file) {
            const url = URL.createObjectURL(file);
            setPreview(url);
            onAnalyze(file);
        }
    };

    return (
        <div className="w-full max-w-2xl mx-auto mb-20 animate-fade-in delay-100">
            <div
                className={`glass-panel relative group rounded-3xl border border-dashed transition-all duration-500 overflow-hidden cursor-pointer
                    ${isLoading
                        ? 'border-sky-500/30 bg-sky-500/5'
                        : 'border-slate-600 hover:border-sky-400/50 hover:bg-white/5'
                    }`}
                style={{ aspectRatio: '16/9', boxShadow: '0 0 40px -10px rgba(56, 189, 248, 0.1)' }}
                onClick={() => !isLoading && fileInputRef.current.click()}
                onDragOver={e => e.preventDefault()}
                onDrop={e => {
                    e.preventDefault();
                    if (!isLoading) {
                        fileInputRef.current.files = e.dataTransfer.files;
                        handleFile({ target: { files: e.dataTransfer.files } });
                    }
                }}
            >
                {/* Ambient Glow */}
                <div className="absolute inset-0 bg-gradient-to-tr from-sky-500/10 via-transparent to-indigo-500/10 opacity-0 group-hover:opacity-100 transition-opacity duration-700"></div>

                <input
                    type="file"
                    ref={fileInputRef}
                    className="hidden"
                    accept="image/*"
                    onChange={handleFile}
                    disabled={isLoading}
                />

                {preview ? (
                    <>
                        <img src={preview} className="absolute inset-0 w-full h-full object-cover transition-transform duration-700 group-hover:scale-105 opacity-90" alt="Preview" />
                        <div className="absolute inset-0 bg-slate-900/60 backdrop-blur-sm opacity-0 group-hover:opacity-100 transition-opacity duration-300 flex items-center justify-center">
                            <span className="glass-button px-6 py-3 rounded-full text-white text-sm font-medium flex items-center gap-2">
                                <Icons.Upload /> Replace Image
                            </span>
                        </div>
                    </>
                ) : (
                    <div className="absolute inset-0 flex flex-col items-center justify-center p-8 text-center z-10">
                        <div className="w-20 h-20 rounded-2xl bg-white/5 backdrop-blur-md flex items-center justify-center mb-6 group-hover:scale-110 transition-transform duration-300 border border-white/10 shadow-lg shadow-black/20">
                            <Icons.Upload />
                        </div>
                        <h3 className="text-2xl font-serif font-bold text-white mb-2 drop-shadow-md">Upload Specimen</h3>
                        <p className="text-sm text-slate-400 max-w-xs leading-relaxed font-light">
                            Drag & drop underwater imagery to initialize <span className="text-sky-400">spectral analysis</span>.
                        </p>
                    </div>
                )}

                {isLoading && (
                    <div className="absolute inset-0 bg-slate-900/80 backdrop-blur-md flex flex-col items-center justify-center z-20">
                        <div className="relative w-16 h-16 mb-4">
                            <div className="absolute inset-0 border-4 border-slate-700 rounded-full"></div>
                            <div className="absolute inset-0 border-4 border-sky-500 border-t-transparent rounded-full animate-spin"></div>
                        </div>
                        <span className="text-sky-400 font-medium tracking-widest text-xs uppercase animate-pulse">Processing Tri-Stream...</span>
                    </div>
                )}
            </div>
        </div>
    );
};

const AnalysisReport = ({ result, originalImage }) => {
    const [tab, setTab] = useState('original');
    if (!result) return null;

    const { prediction, confidence, probabilities, gradcam_image, attention_image } = result;

    const config = {
        'Healthy': { color: 'text-emerald-400', bar: 'bg-emerald-500' },
        'Bleached': { color: 'text-rose-400', bar: 'bg-rose-500' },
        'PartiallyBleached': { color: 'text-amber-400', bar: 'bg-amber-500' },
        'Dead': { color: 'text-slate-400', bar: 'bg-slate-500' }
    }[prediction] || { color: 'text-slate-400', bar: 'bg-slate-500' };

    return (
        <div className="max-w-6xl mx-auto animate-fade-in pb-24">
            {/* Header */}
            <div className="text-center mb-16">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/5 border border-white/10 text-xs font-mono text-slate-400 mb-6 uppercase tracking-widest">
                    <span>ID: {Math.random().toString(36).substr(2, 9).toUpperCase()}</span>
                    <span>•</span>
                    <span>Confidence: {(confidence * 100).toFixed(1)}%</span>
                </div>
                <h2 className={`text-5xl md:text-7xl font-serif font-bold ${config.color} mb-4 tracking-tight drop-shadow-lg`}>
                    {prediction.replace(/([A-Z])/g, ' $1').trim()}
                </h2>
                <p className="text-slate-500 text-lg font-light">Primary biological classification based on multi-modal inference.</p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12">
                {/* Visualizer Panel */}
                <div className="lg:col-span-8 space-y-6">
                    <div className="glass-panel p-2 rounded-3xl">
                        <div className="relative aspect-video bg-slate-900/50 rounded-2xl overflow-hidden group">
                            {tab === 'original' && (
                                originalImage
                                    ? <img src={originalImage} className="w-full h-full object-contain" alt="Original Specimen" />
                                    : <div className="absolute inset-0 flex items-center justify-center text-slate-600">Image Source Unavailable</div>
                            )}
                            {tab === 'gradcam' && gradcam_image && <img src={`data:image/png;base64,${gradcam_image}`} className="w-full h-full object-contain" />}
                            {tab === 'attention' && attention_image && <img src={`data:image/png;base64,${attention_image}`} className="w-full h-full object-contain" />}

                            {/* Tab Switcher Floating */}
                            <div className="absolute bottom-6 left-1/2 -translate-x-1/2 flex items-center gap-1 bg-black/60 backdrop-blur-xl p-1.5 rounded-full border border-white/10 opacity-0 translate-y-4 group-hover:opacity-100 group-hover:translate-y-0 transition-all duration-300">
                                {['Original', 'GradCAM', 'Attention'].map(t => (
                                    <button
                                        key={t}
                                        onClick={() => setTab(t.toLowerCase())}
                                        className={`px-4 py-1.5 rounded-full text-xs font-semibold transition-all ${tab === t.toLowerCase() ? 'bg-white text-slate-900 shadow-lg' : 'text-slate-300 hover:text-white hover:bg-white/10'
                                            }`}
                                    >
                                        {t}
                                    </button>
                                ))}
                            </div>
                        </div>
                    </div>
                </div>

                {/* Metrics Panel */}
                <div className="lg:col-span-4 self-center">
                    <div className="glass-panel p-8 rounded-3xl h-full">
                        <h3 className="text-sm font-bold text-slate-300 uppercase tracking-widest mb-8 border-b border-white/5 pb-4">Analysis Metrics</h3>

                        <div className="space-y-6">
                            {probabilities && Object.entries(probabilities).map(([cls, score]) => (
                                <div key={cls}>
                                    <div className="flex justify-between text-sm mb-2">
                                        <span className={`font-medium ${cls === prediction ? 'text-white' : 'text-slate-500'}`}>
                                            {cls.replace(/([A-Z])/g, ' $1').trim()}
                                        </span>
                                        <span className="text-slate-400 font-mono">{(score * 100).toFixed(1)}%</span>
                                    </div>
                                    <div className="h-1.5 w-full bg-slate-800/50 rounded-full overflow-hidden">
                                        <div
                                            className={`h-full rounded-full transition-all duration-1000 ${cls === prediction ? config.bar : 'bg-slate-600'}`}
                                            style={{ width: `${score * 100}%`, opacity: cls === prediction ? 1 : 0.3 }}
                                        ></div>
                                    </div>
                                </div>
                            ))}
                        </div>

                        <div className="mt-10 pt-8 border-t border-white/5">
                            <h4 className="text-xs font-bold text-sky-400 mb-3 flex items-center gap-2">
                                <Icons.Analyze />
                                AI REASONING
                            </h4>
                            <p className="text-sm text-slate-400 leading-relaxed font-light">
                                {tab === 'gradcam' ? "The model is focusing on surface texture irregularities characteristic of this class metrics." :
                                    tab === 'attention' ? "Global context attention illustrates the morphological features driving the decision." :
                                        "The Tri-Stream architecture combines spectral color data with spatial textures to form this diagnosis."}
                            </p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
};

const ReefMap = () => {
    const [points, setPoints] = useState([]);
    const mapRef = useRef(null);
    const markersRef = useRef(null);

    useEffect(() => {
        axios.get('/geospatial').then(res => setPoints(res.data.points)).catch(() => { });

        if (!mapRef.current && document.getElementById('map-canvas')) {
            const map = L.map('map-canvas').setView([10.5, 72.6], 5);
            L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
                attribution: '&copy; CARTO',
                maxZoom: 19
            }).addTo(map);
            mapRef.current = map;
            markersRef.current = L.layerGroup().addTo(map);
        }
    }, []);

    useEffect(() => {
        if (markersRef.current && points.length) {
            markersRef.current.clearLayers();
            points.forEach(pt => {
                let color = '#10b981';
                if (pt.class_name === 'Bleached') color = '#f43f5e';
                if (pt.class_name === 'PartiallyBleached') color = '#f59e0b';

                L.circleMarker([pt.lat, pt.lon], {
                    radius: 5,
                    color: color,
                    fillColor: color,
                    fillOpacity: 0.7,
                    weight: 0
                }).addTo(markersRef.current)
                    .bindPopup(`<strong style="color:${color}">${pt.region}</strong><br>${pt.class_name}`);
            });
        }
    }, [points]);

    return (
        <div className="animate-fade-in pb-20 pt-10 container mx-auto px-6">
            <div className="text-center mb-12">
                <h2 className="text-4xl font-serif font-bold text-white mb-2">Global Surveillance</h2>
                <p className="text-slate-400">Real-time telemetry from CoralVision autonomous buoys.</p>
            </div>

            <div className="glass-panel p-2 rounded-3xl h-[600px] w-full relative">
                <div id="map-canvas" className="w-full h-full rounded-2xl bg-slate-900"></div>
            </div>
        </div>
    );
};

const App = () => {
    const [page, setPage] = useState('home');
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [preview, setPreview] = useState(null); // Lifted state

    const handleAnalyze = async (file) => {
        setLoading(true);
        const formData = new FormData();
        formData.append('file', file);
        try {
            const res = await axios.post('/predict', formData);
            setResult(res.data);
            setTimeout(() => window.scrollTo({ top: window.innerHeight * 0.8, behavior: 'smooth' }), 100);
        } catch (e) {
            alert('Analysis Error: Check backend.');
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="pt-24 min-h-screen">
            <NavBar setPage={setPage} currentPage={page} />

            <main>
                {page === 'home' && (
                    <>
                        <section className="container mx-auto px-6 pt-12 pb-20 text-center">
                            <h1 className="text-6xl md:text-8xl font-serif font-medium text-slate-100 mb-8 tracking-tighter opacity-90 drop-shadow-md">
                                Ocean <span className="text-transparent bg-clip-text bg-gradient-to-r from-sky-400 to-indigo-400">Insight</span>
                            </h1>
                            <p className="text-xl text-slate-400 font-light max-w-2xl mx-auto mb-12 leading-relaxed">
                                Advanced spectral diagnostics for marine ecosystem preservation.
                                Utilizing hybrid neural architectures to quantify coral health with precision.
                            </p>

                            <UploadArea
                                onAnalyze={handleAnalyze}
                                isLoading={loading}
                                preview={preview}
                                setPreview={setPreview}
                            />
                        </section>

                        <AnalysisReport
                            result={result}
                            originalImage={preview}
                        />
                    </>
                )}

                {page === 'map' && <ReefMap />}

                {page === 'report' && (
                    <div className="container mx-auto px-6 py-12 max-w-4xl">
                        <div className="glass-panel p-12 rounded-3xl">
                            <h2 className="text-3xl font-serif font-bold text-white mb-8">Technical Specification</h2>
                            <div className="prose prose-invert max-w-none text-slate-300 font-light">
                                <p className="text-lg">
                                    CoralVision implements a <strong>Tri-Stream Hybrid Architecture</strong> for robust classification in turbid environments.
                                </p>
                                <ul className="space-y-4 my-8 list-none pl-0">
                                    <li className="flex gap-4">
                                        <span className="font-mono text-sky-400">01.</span>
                                        <span><strong>Spatial Stream (ResNet50)</strong>: Extracts local textural features (polyps, surface roughness) from high-resolution RGB inputs.</span>
                                    </li>
                                    <li className="flex gap-4">
                                        <span className="font-mono text-sky-400">02.</span>
                                        <span><strong>Contextual Stream (ViT)</strong>: Vision Transformers analyze global colony morphology to distinguish structural health indicators.</span>
                                    </li>
                                    <li className="flex gap-4">
                                        <span className="font-mono text-sky-400">03.</span>
                                        <span><strong>Spectral Stream (Custom CNN)</strong>: Operates on HSV color space to strictly learn differentiable color boundaries for bleaching detection.</span>
                                    </li>
                                </ul>
                            </div>
                        </div>
                    </div>
                )}
            </main>

            <footer className="text-center py-8 text-slate-700 text-xs font-mono uppercase tracking-widest border-t border-white/5 mx-6">
                &copy; 2026 CoralVision Research Group • IEEE Compliant System
            </footer>
        </div>
    );
};

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
