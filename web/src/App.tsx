import Scan from "./Scan";

export default function App() {
  return (
    <main>
      <header>
        <p className="brand">KrishiMitra</p>
        <h1>Check a leaf</h1>
        <p>Fill the frame with one leaf in daylight. Keep the edges visible and tap to focus.</p>
      </header>
      <Scan />
    </main>
  );
}
