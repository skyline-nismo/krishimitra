import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import type { ScanResult } from "./api";

const fetchMock = vi.fn<typeof fetch>();
const photo = new File(["synthetic fixture"], "leaf.png", { type: "image/png" });

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", (url: string, options: RequestInit) =>
    url === "/api/v1/crops" ? Promise.resolve(Response.json(["tomato"])) : fetchMock(url, options));
  vi.stubGlobal("URL", class extends URL {
    static createObjectURL = vi.fn(() => "blob:preview");
    static revokeObjectURL = vi.fn();
  });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function submitPhoto(file = photo) {
  const user = userEvent.setup();
  render(<App />);
  await user.upload(screen.getByLabelText("Crop photo"), file);
  await user.selectOptions(screen.getByLabelText("Crop (optional)"), "tomato");
  await user.click(screen.getByRole("button", { name: "Scan photo" }));
}

it.each([0, 1])("checks the 8 MiB limit with %i extra bytes before upload", async (extra) => {
  const file = new File([new Uint8Array(8 * 1024 * 1024 + extra)], "leaf.png", { type: "image/png" });
  fetchMock.mockResolvedValue(new Response(null, { status: 413 }));
  await submitPhoto(file);

  expect(screen.getByText(/up to 8 MiB and 16 megapixels/)).toBeTruthy();
  expect((await screen.findByRole("alert")).textContent).toContain("up to 8 MiB");
  expect(fetchMock).toHaveBeenCalledTimes(extra === 0 ? 1 : 0);
});

it("submits the selected photo, displays loading and renders the scan result", async () => {
  let resolveResponse!: (response: Response) => void;
  fetchMock.mockReturnValue(new Promise((resolve) => { resolveResponse = resolve; }));
  await submitPhoto();

  expect(screen.getByRole("img", { name: /preview/i }).getAttribute("src")).toBe("blob:preview");
  expect(screen.getByRole("status").textContent).toContain("Scanning your photo");
  const [url, options] = fetchMock.mock.calls[0];
  expect(url).toBe("/api/v1/scans");
  expect(options?.method).toBe("POST");
  const body = options?.body as FormData;
  expect(body.get("image")).toBe(photo);
  expect(body.get("crop")).toBe("tomato");
  expect(body.get("save")).toBe("false");

  resolveResponse(Response.json({
    status: "possible_disease",
    crop: "tomato",
    disease: "Synthetic disease",
    reason: "Synthetic reason",
    action: "Retake the photo in daylight.",
    modelVersion: "test-only",
    saved: false,
    requestId: "test-id",
  } satisfies ScanResult));

  expect(await screen.findByRole("heading", { name: "Possible disease" })).toBeTruthy();
  expect(screen.getByText("Retake the photo in daylight.")).toBeTruthy();
  expect(screen.getByText(/Check another leaf and consult/)).toBeTruthy();
  expect(screen.queryByText(/Scanning your photo/)).toBeNull();
});

it.each([
  [503, "The scan model is unavailable."],
  ["network", "Could not reach the scanner."],
])("recovers from a %s error", async (failure, message) => {
  if (typeof failure === "number") {
    fetchMock.mockResolvedValue(new Response(null, { status: failure }));
  } else {
    fetchMock.mockRejectedValue(new TypeError("Synthetic network error"));
  }
  await submitPhoto();

  expect((await screen.findByRole("alert")).textContent).toContain(message);
  expect(screen.queryByText(/Scanning your photo/)).toBeNull();
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Retry" }).disabled).toBe(false);
});

it.each([20_000, 31_000])("handles a scan response delayed by %i ms", async (delay) => {
  const user = userEvent.setup();
  render(<App />);
  await user.upload(screen.getByLabelText("Crop photo"), photo);
  vi.useFakeTimers();
  vi.spyOn(AbortSignal, "timeout").mockImplementation((ms) => {
    const deadline = new AbortController();
    setTimeout(() => deadline.abort(), ms);
    return deadline.signal;
  });
  fetchMock.mockImplementation((_url, options) => new Promise((resolve, reject) => {
    const response = setTimeout(() => resolve(Response.json({ status: "healthy" })), delay);
    options?.signal?.addEventListener("abort", () => {
      clearTimeout(response);
      reject(options.signal?.reason);
    });
  }));
  fireEvent.click(screen.getByRole("button", { name: "Scan photo" }));

  await act(() => vi.advanceTimersByTimeAsync(16_000));
  expect(screen.getByRole("status").textContent).toContain("Scanning your photo");
  await act(() => vi.advanceTimersByTimeAsync(delay - 16_000));
  expect(screen.queryByText(/Scanning your photo/)).toBeNull();
  if (delay < 30_000) {
    expect(screen.getByText(/No signs of the conditions we checked/)).toBeTruthy();
  } else {
    expect(screen.getByRole("alert").textContent).toContain("The scan timed out. Please try again.");
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Retry" }).disabled).toBe(false);
  }
});

it.each([
  ["healthy", "no_checked_signs", /No signs of the conditions we checked/],
  ["uncertain", "blur", /tap the leaf to focus/],
  ["uncertain", "dark", /Move into daylight/],
  ["uncertain", "low_confidence", /closer photo/],
])("guides the user after %s (%s)", async (status, reason, message) => {
  fetchMock.mockResolvedValue(Response.json({ status, reason, disease: null }));
  await submitPhoto();
  expect(await screen.findByText(message)).toBeTruthy();
});

it("keeps a local camera preview through a busy response and releases it on retake", async () => {
  const user = userEvent.setup();
  fetchMock.mockResolvedValueOnce(new Response(null, { status: 429 }))
    .mockResolvedValueOnce(Response.json({ status: "healthy" }));
  render(<App />);
  const camera = screen.getByLabelText("Take a photo");
  expect(camera.getAttribute("capture")).toBe("environment");
  await user.upload(camera, photo);
  expect(fetchMock).not.toHaveBeenCalled();
  expect(screen.getByText(/send this photo to the server/)).toBeTruthy();
  await user.click(screen.getByText("Scan photo"));
  expect(await screen.findByRole("alert")).toBeTruthy();
  expect(screen.getByRole("img")).toBeTruthy();
  await user.click(screen.getByText("Retry"));
  expect(await screen.findByText(/No signs/)).toBeTruthy();
  await user.click(screen.getByText("Retake"));
  expect(screen.queryByRole("img")).toBeNull();
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview");
});
