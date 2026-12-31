import { useEffect, useState, type FormEvent } from "react";
import { MAX_PHOTO_MIB, supportedCrops, scanImage, type ScanResult } from "./api";
import Result from "./Result";

type ScanState =
  | { kind: "idle" | "loading" }
  | { kind: "result"; result: ScanResult }
  | { kind: "error"; message: string };

export default function Scan() {
  const [image, setImage] = useState<File>();
  const [crops, setCrops] = useState<string[]>([]);
  const [crop, setCrop] = useState("");
  const [preview, setPreview] = useState<string>();
  const [scan, setScan] = useState<ScanState>({ kind: "idle" });
  const loading = scan.kind === "loading";

  useEffect(() => {
    if (!image) {
      setPreview(undefined);
      return;
    }
    const url = URL.createObjectURL(image);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [image]);

  useEffect(() => {
    const controller = new AbortController();
    supportedCrops(controller.signal).then(setCrops).catch(() => setCrops([]));
    return () => controller.abort();
  }, []);

  function choose(file?: File) {
    setImage(file);
    setScan({ kind: "idle" });
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!image || loading) return;
    setScan({ kind: "loading" });
    try {
      setScan({ kind: "result", result: await scanImage(image, crop) });
    } catch (error) {
      setScan({
        kind: "error",
        message: error instanceof Error ? error.message : "The scan failed. Please try again.",
      });
    }
  }

  return (
    <>
      <form onSubmit={submit}>
        <fieldset disabled={loading}>
          <legend>Leaf photo</legend>
          {!image && (
            <>
              <label htmlFor="camera">Take a photo</label>
              <input id="camera" type="file" capture="environment"
                accept="image/jpeg,image/png,image/webp" aria-describedby="photo-formats"
                onChange={event => choose(event.currentTarget.files?.[0])} />
              <label htmlFor="image">Crop photo</label>
              <input id="image" type="file" accept="image/jpeg,image/png,image/webp"
                aria-describedby="photo-formats"
                onChange={event => choose(event.currentTarget.files?.[0])} />
            </>
          )}
          <small id="photo-formats">
            Still JPEG, PNG, or WebP, up to {MAX_PHOTO_MIB} MiB and 16 megapixels
          </small>
          {preview && <img src={preview} alt="Preview of the selected crop photo" />}
          {image && <button className="secondary" type="button" onClick={() => choose()}>Retake</button>}
          <label htmlFor="crop">Crop (optional)</label>
          <select
            id="crop"
            disabled={!crops.length}
            value={crop}
            onChange={(event) => {
              setCrop(event.currentTarget.value);
              setScan({ kind: "idle" });
            }}
          >
            <option value="">{crops.length ? "Select a crop" : "Crop list unavailable"}</option>
            {crops.map(name => (
              <option key={name} value={name}>
                {name[0].toUpperCase() + name.slice(1).replaceAll("_", " ")}
              </option>
            ))}
          </select>
          <small>When you scan, we send this photo to the server for analysis and discard it after processing.</small>
          <button type="submit" disabled={!image || loading}>
            {scan.kind === "error" ? "Retry" : "Scan photo"}
          </button>
        </fieldset>
      </form>
      <div role="status">
        {loading && <p>Scanning your photo...</p>}
        {scan.kind === "result" && <Result result={scan.result} />}
      </div>
      {scan.kind === "error" && <p className="feedback error" role="alert">{scan.message}</p>}
    </>
  );
}
