import React, { useState, useRef, useEffect } from 'react';
import { 
  Mic, Square, Volume2, Languages, History, Play, Pause, 
  Type, Send, ArrowRightLeft, Copy, Download, Trash2, 
  Sun, Moon, Clock, X, Loader2, Award, Zap, BarChart3
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const LANGUAGES = [
  "Auto-Detect", "English", "Hindi", "Telugu", "Tamil", "Kannada", "Malayalam", "Bengali", "Marathi", "Gujarati", "Punjabi",
  "French", "Spanish", "German", "Chinese", "Japanese", "Russian", "Arabic", "Portuguese", "Italian"
];

function App() {
  const [mode, setMode] = useState('voice');
  const [sourceLang, setSourceLang] = useState('Auto-Detect');
  const [targetLang, setTargetLang] = useState('Hindi');
  const [textInput, setTextInput] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [showHistory, setShowHistory] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [theme, setTheme] = useState('dark');
  const [volumeLevel, setVolumeLevel] = useState(0);
  const [avgAccuracy, setAvgAccuracy] = useState(0);

  const mediaRecorder = useRef(null);
  const audioChunks = useRef([]);
  const audioPlayer = useRef(null);
  const sourceAudioPlayer = useRef(null);
  const analyser = useRef(null);
  const animationFrame = useRef(null);

  useEffect(() => {
    const saved = localStorage.getItem('vb_hist'); if (saved) {
      const parsed = JSON.parse(saved);
      setHistory(parsed);
      calculateAvgAccuracy(parsed);
    }
    const savedTheme = localStorage.getItem('vb_theme'); if (savedTheme) setTheme(savedTheme);
  }, []);

  const calculateAvgAccuracy = (hist) => {
    const scores = hist.filter(h => h.accuracy).map(h => h.accuracy);
    if (scores.length > 0) {
      const avg = Math.round(scores.reduce((a, b) => a + b) / scores.length);
      setAvgAccuracy(avg);
    }
  };

  useEffect(() => {
    localStorage.setItem('vb_hist', JSON.stringify(history));
    calculateAvgAccuracy(history);
  }, [history]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('vb_theme', theme);
  }, [theme]);

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const source = ctx.createMediaStreamSource(stream);
      analyser.current = ctx.createAnalyser();
      source.connect(analyser.current);
      const data = new Uint8Array(analyser.current.frequencyBinCount);
      const update = () => {
        analyser.current.getByteFrequencyData(data);
        setVolumeLevel(data.reduce((a,b)=>a+b)/data.length);
        animationFrame.current = requestAnimationFrame(update);
      };
      update();

      mediaRecorder.current = new MediaRecorder(stream);
      audioChunks.current = [];
      mediaRecorder.current.ondataavailable = (e) => audioChunks.current.push(e.data);
      mediaRecorder.current.onstop = async () => {
        setIsRecording(false);
        const blob = new Blob(audioChunks.current, { type: 'audio/wav' });
        await translate(blob);
        cancelAnimationFrame(animationFrame.current);
        ctx.close();
      };
      mediaRecorder.current.start();
      setIsRecording(true);
    } catch (e) { alert("Mic access denied"); }
  };

  const translate = async (audioData) => {
    setIsProcessing(true); setResult(null);
    const fd = new FormData();
    fd.append('file', audioData, 'v.wav'); fd.append('source_lang', sourceLang); fd.append('target_lang', targetLang);
    try {
      const res = await axios.post(`${API_BASE_URL}/translate-voice`, fd);
      const item = { ...res.data, source: sourceLang === 'Auto-Detect' ? res.data.detected_source_lang : sourceLang, target: targetLang, id: Date.now() };
      setResult(item); setHistory(prev => [item, ...prev].slice(0, 10));
    } catch (e) { alert("AI error"); } finally { setIsProcessing(false); }
  };

  const translateText = async () => {
    if (!textInput.trim()) return;
    setIsProcessing(true); setResult(null);
    const fd = new FormData();
    fd.append('text', textInput); fd.append('source_lang', sourceLang === 'Auto-Detect' ? 'English' : sourceLang); fd.append('target_lang', targetLang);
    try {
      const res = await axios.post(`${API_BASE_URL}/translate-text`, fd);
      const item = { ...res.data, source: sourceLang === 'Auto-Detect' ? 'English' : sourceLang, target: targetLang, id: Date.now(), accuracy: 100 };
      setResult(item); setHistory(prev => [item, ...prev].slice(0, 10));
    } catch (e) { alert("AI error"); } finally { setIsProcessing(false); }
  };

  const play = (url, isSource = false) => {
    const p = isSource ? sourceAudioPlayer : audioPlayer;
    if (p.current) p.current.pause();
    const a = new Audio(`${API_BASE_URL}${url}`);
    a.playbackRate = parseFloat(playbackSpeed);
    p.current = a;
    
    // Safety check: ensure speed is applied after metadata is loaded
    a.onloadedmetadata = () => {
      a.playbackRate = parseFloat(playbackSpeed);
    };
    
    a.play().catch(e => console.error("Playback failed", e));
  };

  // Sync speed change instantly even if already playing
  useEffect(() => {
    if (audioPlayer.current) audioPlayer.current.playbackRate = parseFloat(playbackSpeed);
    if (sourceAudioPlayer.current) sourceAudioPlayer.current.playbackRate = parseFloat(playbackSpeed);
  }, [playbackSpeed]);

  return (
    <>
      <nav className="nav-blur">
        <div className="nav-content">
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <Languages size={28} color="#6366f1" />
            <h1 style={{ fontSize: '1.5rem', fontWeight: 700 }}>VocalBridge</h1>
          </div>
          <div style={{ display: 'flex', gap: '10px' }}>
            {avgAccuracy > 0 && (
              <div className="accuracy-pill d-none d-md-flex">
                <Award size={16} /> <span>Session Accuracy: {avgAccuracy}%</span>
              </div>
            )}
            <button onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} className="btn-modern btn-ghost"><Sun size={20}/></button>
            <button onClick={() => setShowHistory(true)} className="btn-modern btn-ghost"><History size={20}/></button>
          </div>
        </div>
      </nav>

      <main className="main-container">
        {/* Quality Banner */}
        <AnimatePresence>
          {result?.accuracy && (
            <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="quality-banner">
              <Zap size={16} /> AI Confidence Score: <span style={{ fontWeight: 800, marginLeft: '5px' }}>{result.accuracy}%</span>
              <div className="progress-bg"><div className="progress-fill" style={{ width: `${result.accuracy}%` }} /></div>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="glass-card">
          <div className="lang-grid">
            <div>
              <span className="badge-lang">From</span>
              <select value={sourceLang} onChange={(e)=>setSourceLang(e.target.value)} className="custom-select">
                {LANGUAGES.map(l => <option key={l}>{l}</option>)}
              </select>
            </div>
            <button className="btn-modern btn-ghost" style={{ marginTop: '20px' }} onClick={()=>{const t=sourceLang; setSourceLang(targetLang); setTargetLang(t);}}><ArrowRightLeft size={20}/></button>
            <div>
              <span className="badge-lang">To</span>
              <select value={targetLang} onChange={(e)=>setTargetLang(e.target.value)} className="custom-select">
                {LANGUAGES.filter(l=>l!=='Auto-Detect').map(l => <option key={l}>{l}</option>)}
              </select>
            </div>
          </div>
          <div style={{ display: 'flex', gap: '10px', marginTop: '30px', borderTop: '1px solid var(--border)', paddingTop: '20px' }}>
            <button className={`btn-modern btn-ghost ${mode==='voice'?'active':''}`} onClick={()=>setMode('voice')}><Mic size={18}/> Voice</button>
            <button className={`btn-modern btn-ghost ${mode==='text'?'active':''}`} onClick={()=>setMode('text')}><Type size={18}/> Text</button>
            <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span style={{ fontSize: '0.8rem', fontWeight: 700, opacity: 0.5 }}>SPEED</span>
              <select className="speed-badge" value={playbackSpeed} onChange={(e)=>setPlaybackSpeed(e.target.value)}>
                <option value="0.5">0.5x</option>
                <option value="0.75">0.75x</option>
                <option value="1.0">1.0x</option>
                <option value="1.25">1.25x</option>
                <option value="1.5">1.5x</option>
                <option value="1.75">1.75x</option>
                <option value="2.0">2.0x</option>
                <option value="2.5">2.5x</option>
              </select>
            </div>
          </div>
        </div>

        <div className="glass-card" style={{ textAlign: 'center', minHeight: '300px', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
          {mode === 'voice' ? (
            <>
              <div className={`mic-circle ${isRecording?'recording':''}`} onClick={isRecording?()=>mediaRecorder.current.stop():startRecording}>
                {isRecording ? <Square fill="#fff"/> : <Mic size={38}/>}
              </div>
              <h2 style={{ marginTop: '25px', fontWeight: 600 }}>{isRecording ? "Listening..." : isProcessing ? "AI Thinking..." : `Talk in ${sourceLang}`}</h2>
              {isRecording && <div style={{ display: 'flex', gap: '4px', marginTop: '20px' }}>{[...Array(8)].map((_,i)=><div key={i} className="v-bar" style={{ height: `${10+Math.random()*30}px` }}/>)}</div>}
            </>
          ) : (
            <div style={{ width: '100%' }}>
              <textarea placeholder="Type here..." className="textarea-minimal" value={textInput} onChange={(e)=>setTextInput(e.target.value)} />
              <button className="btn-modern btn-primary" style={{ width: '100%', marginTop: '20px', justifyContent: 'center' }} onClick={translateText} disabled={isProcessing}>
                {isProcessing ? <Loader2 className="spinner"/> : <Send size={20}/>} <span>Translate Now</span>
              </button>
            </div>
          )}
        </div>

        {result && (
          <div className="glass-card">
            <div className="lang-grid">
              <div style={{ borderRight: '1px solid var(--border)', paddingRight: '20px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="badge-lang">{result.source}</span>
                  <div style={{ display: 'flex', gap: '10px' }}>
                    <button className="btn-modern btn-ghost" style={{ padding: '6px', borderRadius: '8px' }} onClick={()=>navigator.clipboard.writeText(result.source_text)}><Copy size={16}/></button>
                    <a href={`${API_BASE_URL}${result.source_audio_url}`} download={`original_${Date.now()}.mp3`} className="btn-modern btn-ghost" style={{ padding: '6px', borderRadius: '8px', textDecoration: 'none', color: 'inherit' }}>
                      <Download size={16}/>
                    </a>
                  </div>
                </div>
                <p style={{ fontSize: '1.2rem', marginBottom: '20px', marginTop: '10px' }}>{result.source_text}</p>
                <button className="btn-modern btn-ghost" style={{ width: '100%', justifyContent: 'center' }} onClick={()=>play(result.source_audio_url, true)}><Volume2 size={18}/> Listen Original</button>
              </div>
              <div style={{ textAlign: 'center' }}><ArrowRightLeft size={16} opacity={0.3}/></div>
              <div style={{ paddingLeft: '20px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="badge-lang" style={{ color: '#10b981' }}>{result.target}</span>
                  <div style={{ display: 'flex', gap: '10px' }}>
                    <button className="btn-modern btn-ghost" style={{ padding: '6px', borderRadius: '8px' }} onClick={()=>navigator.clipboard.writeText(result.translated_text)}><Copy size={16}/></button>
                    <a href={`${API_BASE_URL}${result.audio_url}`} download={`translation_${Date.now()}.mp3`} className="btn-modern btn-ghost" style={{ padding: '6px', borderRadius: '8px', textDecoration: 'none', color: 'inherit' }}>
                      <Download size={16}/>
                    </a>
                  </div>
                </div>
                <p style={{ fontSize: '1.2rem', fontWeight: 600, color: '#6366f1', marginBottom: '20px', marginTop: '10px' }}>{result.translated_text}</p>
                <button className="btn-modern btn-primary" style={{ width: '100%', justifyContent: 'center' }} onClick={()=>play(result.audio_url)}><Volume2 size={18}/> Listen Translation</button>
              </div>
            </div>
          </div>
        )}
      </main>

      <AnimatePresence>
        {showHistory && (
          <motion.div initial={{ x: 400 }} animate={{ x: 0 }} exit={{ x: 400 }} className="history-drawer">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '30px' }}>
              <h2 style={{ fontSize: '1.2rem', fontWeight: 700 }}>History</h2>
              <button onClick={()=>setShowHistory(false)} className="btn-modern btn-ghost"><X size={20}/></button>
            </div>
            <div style={{ overflowY: 'auto', height: 'calc(100% - 100px)' }}>
              {history.map(h => (
                <div key={h.id} className="glass-card" style={{ padding: '15px', marginBottom: '15px', fontSize: '0.9rem', cursor: 'pointer' }} onClick={()=>{setResult(h); setShowHistory(false);}}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <div style={{ opacity: 0.5, marginBottom: '5px' }}>{h.source} ➔ {h.target}</div>
                    {h.accuracy && <div style={{ fontSize: '0.7rem', color: '#10b981' }}>{h.accuracy}%</div>}
                  </div>
                  <div style={{ fontWeight: 600 }}>{h.translated_text}</div>
                </div>
              ))}
              {history.length === 0 && <p style={{ opacity: 0.5, textAlign: 'center', marginTop: '50px' }}>No history yet</p>}
            </div>
            <button onClick={()=>{setHistory([]); setAvgAccuracy(0);}} className="btn-modern btn-ghost" style={{ width: '100%', color: '#f43f5e', marginTop: '20px', justifyContent: 'center' }}><Trash2 size={18}/> Clear</button>
          </motion.div>
        )}
      </AnimatePresence>

      <style dangerouslySetInnerHTML={{ __html: `
        .accuracy-pill { background: rgba(16, 185, 129, 0.1); color: #10b981; padding: 8px 16px; border-radius: 20px; font-size: 0.85rem; font-weight: 700; display: flex; align-items: center; gap: 8px; border: 1px solid rgba(16, 185, 129, 0.2); }
        .quality-banner { width: 100%; max-width: 800px; background: rgba(99, 102, 241, 0.05); border: 1px solid var(--border); border-radius: 16px; padding: 15px 20px; font-size: 0.9rem; margin-bottom: 20px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
        .progress-bg { flex-grow: 1; height: 6px; background: rgba(255,255,255,0.05); border-radius: 3px; min-width: 150px; overflow: hidden; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #6366f1, #10b981); border-radius: 3px; transition: width 1s ease-out; }
      ` }} />

      <footer style={{ padding: '40px', opacity: 0.4, fontSize: '0.8rem', textAlign: 'center' }}>
        © 2026 VocalBridge AI • Software Engineering Project
      </footer>
    </>
  );
}

export default App;
