"use client";

import { FormEvent, useEffect, useRef, useState } from "react";

type Paper = {
  paper_id: string;
  title: string;
  authors: string[];
  abstract: string | null;
  publication_year: number | null;
  doi: string | null;
  source_url: string | null;
  pdf_url: string | null;
  provider: "openalex" | "arxiv" | "upload";
  providers: string[];
  full_text_available: boolean;
  uploaded_filename: string | null;
};
type SearchResponse = { papers: Paper[]; provider_errors: Record<string, string>; providers_searched: string[] };
type LibraryResponse = { papers: Paper[] };

const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

function matchesPaper(left: Paper, right: Paper): boolean {
  if (left.paper_id === right.paper_id) return true;
  if (left.doi && right.doi) return left.doi.toLowerCase() === right.doi.toLowerCase();
  return left.title.trim().toLowerCase() === right.title.trim().toLowerCase();
}

async function readError(response: Response): Promise<string> {
  try {
    const payload = await response.json();
    return payload.detail ?? `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

function PaperCard({ paper, saved, busy, onAdd, onRemove }: {
  paper: Paper; saved: boolean; busy: boolean; onAdd: () => void; onRemove: () => void;
}) {
  const fullTextLabel = paper.provider === "upload" ? "PDF uploaded · extraction next" : paper.full_text_available ? "Full text available" : "Abstract only";
  return (
    <article className="paper-card">
      <div className="paper-card-top">
        <span className="provider-tag">{paper.provider === "upload" ? "YOUR UPLOAD" : paper.providers.join(" + ").toUpperCase()}</span>
        <span className={`availability ${paper.full_text_available ? "has-full-text" : "abstract-only"}`}><i />{fullTextLabel}</span>
      </div>
      <h3>{paper.title}</h3>
      <p className="paper-byline">{paper.authors.length ? paper.authors.join(", ") : "Author information unavailable"}{paper.publication_year ? ` · ${paper.publication_year}` : " · Year unavailable"}</p>
      <p className="paper-abstract">{paper.abstract || "No abstract was provided by the source. Open the original record to review available details."}</p>
      <div className="paper-meta">
        <span>{paper.doi ? <>DOI <a href={`https://doi.org/${paper.doi}`} target="_blank" rel="noreferrer">{paper.doi}</a></> : "DOI unavailable"}</span>
        <div className="paper-links">
          {paper.source_url && <a href={paper.source_url} target="_blank" rel="noreferrer">Original source ↗</a>}
          {paper.pdf_url && (paper.provider === "upload" ? <a href={`${apiBase}${paper.pdf_url}`} target="_blank" rel="noreferrer">Open uploaded PDF ↗</a> : <a href={paper.pdf_url} target="_blank" rel="noreferrer">Open PDF ↗</a>)}
        </div>
      </div>
      <div className="paper-card-footer">
        <span>{paper.provider === "upload" ? paper.uploaded_filename : `Record: ${paper.provider}`}</span>
        {saved ? <button className="saved-action" onClick={onRemove} disabled={busy}>{busy ? "Removing…" : "Remove from library"}</button> : <button className="add-paper-button" onClick={onAdd} disabled={busy}>{busy ? "Adding…" : "＋ Add to library"}</button>}
      </div>
    </article>
  );
}

export default function Home() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Paper[]>([]);
  const [library, setLibrary] = useState<Paper[]>([]);
  const [searched, setSearched] = useState(false);
  const [searching, setSearching] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [searchError, setSearchError] = useState("");
  const [libraryError, setLibraryError] = useState("");
  const [providerErrors, setProviderErrors] = useState<Record<string, string>>({});
  const [uploadBusy, setUploadBusy] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetch(`${apiBase}/api/v1/papers/library`)
      .then(async (response) => {
        if (!response.ok) throw new Error(await readError(response));
        return response.json() as Promise<LibraryResponse>;
      })
      .then((data) => setLibrary(data.papers))
      .catch((error: Error) => setLibraryError(error.message));
  }, []);

  async function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) { setSearchError("Enter a research topic, paper title, or keyword."); return; }
    setSearching(true); setSearched(true); setSearchError(""); setProviderErrors({}); setResults([]);
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/search?q=${encodeURIComponent(trimmed)}&limit=20`);
      if (!response.ok) throw new Error(await readError(response));
      const data = await response.json() as SearchResponse;
      setResults(data.papers);
      setProviderErrors(data.provider_errors);
    } catch (error) {
      setSearchError(error instanceof Error ? error.message : "Paper search failed. Please try again.");
    } finally { setSearching(false); }
  }

  async function addPaper(paper: Paper) {
    setBusyId(paper.paper_id);
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/library`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(paper) });
      if (!response.ok) throw new Error(await readError(response));
      const stored = await response.json() as Paper;
      setLibrary((current) => current.some((item) => item.paper_id === stored.paper_id) ? current : [...current, stored]);
      setLibraryError("");
    } catch (error) { setLibraryError(error instanceof Error ? error.message : "Could not add paper."); }
    finally { setBusyId(null); }
  }

  async function removePaper(paper: Paper) {
    setBusyId(paper.paper_id);
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/library/${encodeURIComponent(paper.paper_id)}`, { method: "DELETE" });
      if (!response.ok) throw new Error(await readError(response));
      setLibrary((current) => current.filter((item) => item.paper_id !== paper.paper_id));
    } catch (error) { setLibraryError(error instanceof Error ? error.message : "Could not remove paper."); }
    finally { setBusyId(null); }
  }

  async function uploadPdf(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploadBusy(true); setUploadError("");
    const form = new FormData(); form.append("file", file);
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/upload`, { method: "POST", body: form });
      if (!response.ok) throw new Error(await readError(response));
      const paper = await response.json() as Paper;
      setLibrary((current) => current.some((item) => item.paper_id === paper.paper_id) ? current : [...current, paper]);
    } catch (error) { setUploadError(error instanceof Error ? error.message : "PDF upload failed."); }
    finally { setUploadBusy(false); event.target.value = ""; }
  }

  const showSearchPanel = searching || searched || searchError.length > 0;

  return (
    <main className="workspace">
      <aside className="sidebar">
        <a className="brand" href="#home"><span className="brand-mark">E</span><span>Evidence Desk<small>RESEARCH WORKSPACE</small></span></a>
        <div className="nav-label">WORKSPACE</div>
        <a className="nav-item selected" href="#discovery"><span>⌕</span> Discover papers</a>
        <a className="nav-item" href="#library"><span>▤</span> Paper library <span className="nav-count">{library.length}</span></a>
        <div className="sidebar-bottom"><div className="collection-title">ACTIVE COLLECTION</div><div className="collection-card"><span className="collection-dot"/><span>LLM hallucination<small>{library.length} {library.length === 1 ? "paper" : "papers"} saved</small></span><span className="more">···</span></div><div className="profile"><div className="avatar">R</div><span>Research workspace<small>Local library</small></span><span className="more">⌄</span></div></div>
      </aside>

      <section className="main-area" id="discovery">
        <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> Paper discovery</div><div className="top-actions"><span className="saved">◉ &nbsp;Library stored locally</span><button className="avatar small-avatar" aria-label="Account">R</button></div></header>
        <div className="content paper-content">
          <div className="eyebrow"><span className="eyebrow-dot"/> RESEARCH COLLECTION <span className="separator">/</span> 01</div>
          <div className="heading-row"><div><h1>Find research papers</h1><p className="subtitle">Search OpenAlex and arXiv. Save useful records to your library.</p></div><button className="outline-button upload-trigger" onClick={() => fileInput.current?.click()} disabled={uploadBusy}>↑ &nbsp;{uploadBusy ? "Uploading…" : "Upload PDF"}</button><input ref={fileInput} className="visually-hidden" type="file" accept="application/pdf,.pdf" onChange={uploadPdf} /></div>
          {uploadError && <div className="inline-error" role="alert">{uploadError}</div>}
          <form className="search-card" onSubmit={search}>
            <label htmlFor="paper-query">RESEARCH TOPIC, TITLE, OR KEYWORDS</label>
            <div className="search-row"><span className="search-icon">⌕</span><input id="paper-query" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Try “reducing hallucinations in large language models”"/><button className="ask-button" type="submit" disabled={searching}>{searching ? "Searching…" : "Search papers"}<span>⌕</span></button></div>
            <div className="search-hint">Searches OpenAlex and arXiv together. Results are merged when the same paper appears in both sources.</div>
          </form>

          {showSearchPanel && <section className="results-section" aria-live="polite"><div className="section-heading"><div><h2>Search results</h2><p>{searching ? "Checking academic sources…" : `${results.length} ${results.length === 1 ? "paper" : "papers"} found`}</p></div></div>
              {searchError && <div className="state-card error-state" role="alert"><strong>Search could not be completed</strong><span>{searchError}</span></div>}
              {Object.entries(providerErrors).map(([provider, message]) => <div className="provider-warning" key={provider}><strong>{provider} is temporarily unavailable.</strong> {message}</div>)}
              {searching && <div className="state-card"><span className="loading-dot"/> Searching OpenAlex and arXiv…</div>}
              {!searching && !searchError && results.length === 0 && <div className="state-card"><strong>No papers found</strong><span>Try a broader topic or different keywords. Provider results can vary by coverage.</span></div>}
              <div className="paper-list">{results.map((paper) => {
                const savedPaper = library.find((item) => matchesPaper(item, paper));
                return <PaperCard key={`${paper.provider}:${paper.paper_id}`} paper={paper} saved={Boolean(savedPaper)} busy={busyId === (savedPaper?.paper_id ?? paper.paper_id)} onAdd={() => addPaper(paper)} onRemove={() => savedPaper && removePaper(savedPaper)} />;
              })}</div>
            </section>}

          <section className="library-section" id="library"><div className="section-heading"><div><h2>Your research library</h2><p>Saved source records and PDFs for this workspace.</p></div><span className="library-count">{library.length} SAVED</span></div>
            {libraryError && <div className="inline-error" role="alert">{libraryError}</div>}
            {!libraryError && library.length === 0 && <div className="state-card library-empty"><span className="empty-icon">▤</span><strong>Your library is empty</strong><span>Search academic sources above or upload a PDF to begin collecting papers.</span></div>}
            <div className="paper-list">{library.map((paper) => <PaperCard key={`library:${paper.paper_id}`} paper={paper} saved busy={busyId === paper.paper_id} onAdd={() => addPaper(paper)} onRemove={() => removePaper(paper)} />)}</div>
          </section>

          <footer><span>Evidence Desk <span className="footer-dot">·</span> Research, with receipts.</span><span>Source links are preserved with every saved record</span></footer>
        </div>
      </section>
    </main>
  );
}
