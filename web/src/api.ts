import type { paths } from "./api-types";

export const MAX_PHOTO_MIB = 8;
const sizeError = `Choose a photo up to ${MAX_PHOTO_MIB} MiB, with at most 16 megapixels.`;
const scanPath = "/api/v1/scans" satisfies keyof paths;
type ScanOperation = paths[typeof scanPath]["post"];
type ScanFields = ScanOperation["requestBody"]["content"]["multipart/form-data"];
export type ScanResult = ScanOperation["responses"][200]["content"]["application/json"];

export async function scanImage(
  image: File,
  crop: ScanFields["crop"],
): Promise<ScanResult> {
  if (image.size > MAX_PHOTO_MIB * 1024 * 1024) throw new Error(sizeError);
  const fields = { image, crop: crop || null, save: false } satisfies
    Omit<ScanFields, "image"> & { image: File };
  const body = new FormData();
  for (const [name, value] of Object.entries(fields)) {
    if (value !== null) body.set(name, typeof value === "boolean" ? String(value) : value);
  }

  let response: Response;
  const signal = AbortSignal.timeout(30_000);
  try {
    response = await fetch(scanPath, { method: "POST", body, signal });
    if (response.ok) return await response.json();
  } catch {
    throw new Error(
      signal.aborted
        ? "The scan timed out. Please try again."
        : "Could not reach the scanner. Check your connection and try again.",
    );
  }

  if (response.status === 429) {
    throw new Error("The scanner is busy. Wait a few seconds and retry.");
  }
  if (response.status === 503) {
    throw new Error("The scan model is unavailable. The server may be waking up. Retry in a moment.");
  }
  if (response.status === 413) {
    throw new Error(sizeError);
  }
  if (response.status >= 400 && response.status < 500) {
    throw new Error("Choose a still JPEG, PNG, or WebP image up to 16 megapixels.");
  }
  throw new Error("The scan failed. Please try again.");
}

export async function supportedCrops(signal: AbortSignal): Promise<string[]> {
  const response = await fetch("/api/v1/crops" satisfies keyof paths, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(10_000)]),
  });
  return response.ok ? response.json() : [];
}
