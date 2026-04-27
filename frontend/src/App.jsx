import { useEffect, useMemo, useState } from "react";

const demoFacts = [
  "YOLOv8 plate detector trained on 10,476 images",
  "EasyOCR used as the recognition stage for the local demo",
  "Classical CV preprocessing included segmentation and corner analysis"
];

function StatPill({ label, value }) {
  return (
    <div className="stat-pill">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ResultImage({ title, src }) {
  if (!src) {
    return null;
  }

  return (
    <article className="result-card">
      <div className="result-card-header">
        <span>{title}</span>
      </div>
      <img src={src} alt={title} />
    </article>
  );
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [meta, setMeta] = useState(null);

  useEffect(() => {
    let cancelled = false;

    async function loadMeta() {
      try {
        const response = await fetch("/api/meta");
        const payload = await response.json();
        if (!cancelled) {
          setMeta(payload);
        }
      } catch {
        if (!cancelled) {
          setMeta(null);
        }
      }
    }

    loadMeta();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl("");
      return undefined;
    }

    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);

    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  const assetCards = useMemo(() => {
    if (!meta?.assets?.length) {
      return [];
    }

    return meta.assets.map((assetName) => ({
      title: assetName.replace(".jpg", "").replaceAll("_", " "),
      src: `/assets/${assetName}`
    }));
  }, [meta]);

  async function handleSubmit(event) {
    event.preventDefault();
    if (!selectedFile) {
      setError("Choose an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch("/api/infer", {
        method: "POST",
        body: formData
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Inference failed.");
      }

      setResult(payload);
    } catch (caughtError) {
      setError(caughtError.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page-shell">
      <div className="ambient ambient-left" />
      <div className="ambient ambient-right" />

      <section className="hero-card">
        <div className="hero-copy">
          <p className="eyebrow">Department Demo Interface</p>
          <h1>ANPR Studio</h1>
          <p className="hero-text">
            Local number plate inference with a polished presentation layer for your FA-2
            demonstration. Upload a vehicle image and the app will detect the plate,
            crop it, and read its text on your machine.
          </p>

          <div className="stats-row">
            <StatPill label="Detector" value={meta?.model || "anpr_best.pt"} />
            <StatPill label="Runtime" value={meta?.device || "Loading..."} />
            <StatPill label="Mode" value="Local Inference" />
          </div>

          <div className="fact-strip">
            {demoFacts.map((fact) => (
              <span key={fact}>{fact}</span>
            ))}
          </div>
        </div>

        <div className="hero-panel">
          <form className="upload-card" onSubmit={handleSubmit}>
            <label className="upload-dropzone" htmlFor="imageInput">
              <input
                id="imageInput"
                type="file"
                accept="image/*"
                onChange={(event) => setSelectedFile(event.target.files?.[0] || null)}
              />
              <span className="upload-kicker">Drop image or browse</span>
              <strong>{selectedFile ? selectedFile.name : "Choose a vehicle image"}</strong>
              <small>Supports JPG, PNG, JPEG</small>
            </label>

            <button className="primary-button" type="submit" disabled={loading}>
              {loading ? "Running inference..." : "Run ANPR Demo"}
            </button>

            {error ? <p className="status error">{error}</p> : null}
            {!error && result ? (
              <p className="status success">
                {result.detected
                  ? `Plate detected: ${result.plate_text}`
                  : "No plate was detected in this image."}
              </p>
            ) : null}
          </form>

          <div className="preview-card">
            <div className="preview-label">Input Preview</div>
            {previewUrl ? (
              <img src={previewUrl} alt="Selected preview" className="preview-image" />
            ) : (
              <div className="preview-empty">Your uploaded image preview appears here.</div>
            )}
          </div>
        </div>
      </section>

      <section className="results-grid">
        <div className="results-summary glass">
          <div className="section-title">
            <p>Inference Output</p>
            <h2>Live demo result</h2>
          </div>

          {result ? (
            <div className="summary-content">
              <div className="summary-main">
                <span className="result-tag">{result.detected ? "Detected" : "No detection"}</span>
                <h3>{result.plate_text}</h3>
                <p>
                  Detection confidence:{" "}
                  <strong>{(result.detection_confidence * 100).toFixed(1)}%</strong>
                </p>
                <p>
                  OCR confidence: <strong>{((result.ocr_confidence || 0) * 100).toFixed(1)}%</strong>
                </p>
              </div>

              <div className="candidate-list">
                <p>OCR candidates</p>
                {(result.ocr_candidates || []).length ? (
                  result.ocr_candidates.map((candidate) => (
                    <div className="candidate-row" key={`${candidate.variant}-${candidate.text}`}>
                      <span>{candidate.variant}</span>
                      <strong>{candidate.text}</strong>
                    </div>
                  ))
                ) : (
                  <div className="candidate-row">
                    <span>status</span>
                    <strong>No OCR candidates</strong>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <p className="muted-copy">
              Upload an image to see the detected plate, confidence values, and OCR candidates.
            </p>
          )}
        </div>

        <div className="result-images">
          <ResultImage
            title="Annotated detection"
            src={result?.annotated_image ? `data:image/jpeg;base64,${result.annotated_image}` : ""}
          />
          <ResultImage
            title="Plate crop"
            src={result?.crop_image ? `data:image/jpeg;base64,${result.crop_image}` : ""}
          />
        </div>
      </section>

      <section className="gallery-shell">
        <div className="section-title">
          <p>Project Proof</p>
          <h2>Saved outputs for your submission</h2>
        </div>

        <div className="gallery-grid">
          {assetCards.length ? (
            assetCards.map((asset) => <ResultImage key={asset.src} title={asset.title} src={asset.src} />)
          ) : (
            <div className="glass empty-gallery">
              Backend result images were not found yet. Keep your exported `.jpg` outputs in the
              project root and they will appear here automatically.
            </div>
          )}
        </div>
      </section>
    </main>
  );
}

