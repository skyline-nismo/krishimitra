import type { ScanResult } from "./api";

const guidance: Record<string, string> = {
  blur: "Hold the camera steady and tap the leaf to focus before retaking in daylight.",
  dark: "Move into daylight and keep your shadow off the leaf.",
  low_confidence: "Try a closer photo of one leaf against a plain background.",
  small_gap: "Several conditions look similar. Try another leaf or ask an adviser.",
  unsupported_crop: "We cannot check this crop yet. Choose a supported crop.",
  crop_mismatch: "Check your crop selection and take a new photo of one leaf.",
};

export default function Result({ result }: { result: ScanResult }) {
  return (
    <section className="feedback" aria-labelledby="scan-result">
      {result.status === "healthy" ? (
        <h2 id="scan-result">No signs of the conditions we checked on this leaf</h2>
      ) : result.status === "possible_disease" ? (
        <>
          <h2 id="scan-result">Possible disease</h2>
          <p>{result.disease?.replaceAll("_", " ")}</p>
          <p>Check another leaf and consult a local agricultural adviser before treating the crop.</p>
          {result.action !== "consult_adviser" && <p>{result.action}</p>}
        </>
      ) : (
        <>
          <h2 id="scan-result">Uncertain</h2>
          <p>{guidance[result.reason] ?? "Try a clearer photo of one leaf in daylight."}</p>
        </>
      )}
      {result.crop && <p>Crop: {result.crop.replaceAll("_", " ")}</p>}
    </section>
  );
}
