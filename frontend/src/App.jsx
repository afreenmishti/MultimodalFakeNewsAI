import { useEffect, useState } from "react";

const API_BASE_URL = "http://localhost:5000";

function PredictionResult({ result }) {
  const prediction = String(result.prediction || "").toLowerCase();
  const badgeClass = prediction.includes("uncertain")
    ? "uncertain"
    : prediction.includes("fake")
      ? "fake"
      : "real";

  return (
    <p className={`result ${result.type}`}>
      Prediction:
      <span className={`badge ${badgeClass}`}>{result.prediction}</span>
    </p>
  );
}

function App() {
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");

  const [isTextLoading, setIsTextLoading] = useState(false);
  const [isImageLoading, setIsImageLoading] = useState(false);

  const [textResult, setTextResult] = useState({
    message: false,
    fallback: "Paste article text and run prediction.",
    type: "",
    prediction: "",
    confidence: 0
  });

  const [imageResult, setImageResult] = useState({
    message: false,
    fallback: "Upload an image and run prediction.",
    type: "",
    prediction: "",
    confidence: 0
  });

  async function handleTextPredict() {
    const trimmed = text.trim();

    if (!trimmed) {
      setTextResult({
        message: false,
        type: "error",
        prediction: "",
        confidence: 0,
        fallback: "Please enter news text before predicting."
      });
      return;
    }

    setIsTextLoading(true);
    setTextResult({
      message: false,
      fallback: "Running text analysis...",
      type: "",
      prediction: "",
      confidence: 0
    });

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: trimmed })
      });

      if (!response.ok) {
        throw new Error("Text prediction request failed");
      }

      const data = await response.json();
      setTextResult({
        message: true,
        fallback: "",
        type: "success",
        prediction: data.prediction ?? "Unknown",
        confidence: Number(data.confidence ?? 0) * 100
      });
    } catch (error) {
      setTextResult({
        message: false,
        fallback:
          "Unable to predict text. Ensure backend is running at http://localhost:5000.",
        type: "error",
        prediction: "",
        confidence: 0
      });
    } finally {
      setIsTextLoading(false);
    }
  }

  async function handleImagePredict() {
    if (!file) {
      setImageResult({
        message: false,
        fallback: "Please upload an image before predicting.",
        type: "error",
        prediction: "",
        confidence: 0
      });
      return;
    }

    setIsImageLoading(true);
    setImageResult({
      message: false,
      fallback: "Running image analysis...",
      type: "",
      prediction: "",
      confidence: 0
    });

    const formData = new FormData();
    formData.append("image", file);

    try {
      const response = await fetch(`${API_BASE_URL}/predict-image`, {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        throw new Error("Image prediction request failed");
      }

      const data = await response.json();
      setImageResult({
        message: true,
        fallback: "",
        type: "success",
        prediction: data.prediction ?? "Unknown",
        confidence: Number(data.confidence ?? 0) * 100
      });
    } catch (error) {
      setImageResult({
        message: false,
        fallback:
          "Unable to predict image. Ensure backend is running at http://localhost:5000.",
        type: "error",
        prediction: "",
        confidence: 0
      });
    } finally {
      setIsImageLoading(false);
    }
  }

  const showTextStructuredResult = textResult.message && textResult.prediction;
  const showImageStructuredResult = imageResult.message && imageResult.prediction;

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  return (
    <main className="container">
      <header className="hero">
        <div className="hero-copy">
          <span className="hero-tag">AI-Powered Fact Check</span>
          <h1>Multimodal Fake News Detection</h1>
          <p>Analyze suspicious content with text and image intelligence in one place.</p>
        </div>
        <div className="hero-visuals">
          <div className="hero-image hero-image-main" />
          <div className="hero-image hero-image-side" />
        </div>
      </header>

      <section className="grid">
        <article className="card">
          <h2>Text Detector</h2>
          <p className="subtitle">
            Paste a headline, paragraph, or article body for BERT-powered classification.
          </p>
          <textarea
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder="Paste news text here..."
            rows={7}
          />
          <button onClick={handleTextPredict} disabled={isTextLoading}>
            {isTextLoading ? "Analyzing..." : "Predict Text"}
          </button>
          {showTextStructuredResult ? (
            <PredictionResult result={textResult} />
          ) : (
            <p className={`result ${textResult.type}`}>{textResult.fallback}</p>
          )}
        </article>

        <article className="card">
          <h2>Image Detector</h2>
          <p className="subtitle">
            Upload screenshots or visual claims for CNN-based fake news analysis.
          </p>
          <input
            type="file"
            accept="image/*"
            onChange={(event) => {
              const selectedFile = event.target.files?.[0] || null;
              setFile(selectedFile);
              if (previewUrl) {
                URL.revokeObjectURL(previewUrl);
              }
              setPreviewUrl(selectedFile ? URL.createObjectURL(selectedFile) : "");
            }}
          />
          <div className="preview-wrap">
            {previewUrl ? (
              <img src={previewUrl} alt="Uploaded preview" className="preview-image" />
            ) : (
              <div className="preview-placeholder">Image preview will appear here</div>
            )}
          </div>
          <button onClick={handleImagePredict} disabled={isImageLoading}>
            {isImageLoading ? "Analyzing..." : "Predict Image"}
          </button>
          {showImageStructuredResult ? (
            <PredictionResult result={imageResult} />
          ) : (
            <p className={`result ${imageResult.type}`}>{imageResult.fallback}</p>
          )}
        </article>
      </section>
    </main>
  );
}

export default App;
