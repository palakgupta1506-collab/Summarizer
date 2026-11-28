"use client";

import { useEffect, useState } from "react";

type Health = { status: string; service: string; version: string };

const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${apiBase}/api/v1/health`)
      .then((response) => {
        if (!response.ok) throw new Error("API unavailable");
        return response.json() as Promise<Health>;
      })
      .then((data) => active && setHealth(data))
      .catch(() => active && setHealth(null));
    return () => { active = false; };
  }, []);

  return (
    <main className="workspace">
      <aside className="sidebar">
        <a className="brand" href="#home"><span className="brand-mark">E</span><span>Evidence Desk<small>RESEARCH WORKSPACE</small></span></a>
        <div className="nav-label">WORKSPACE</div>
        <a className="nav-item selected" href="#overview"><span>◫</span> Overview</a>
        <a className="nav-item" href="#library"><span>▤</span> Paper library <span className="nav-count">0</span></a>
        <a className="nav-item" href="#compare"><span>⇄</span> Compare studies</a>
        <div className="sidebar-bottom"><div className="collection-title">ACTIVE COLLECTION</div><div className="collection-card"><span className="collection-dot"/><span>LLM hallucination<small>Research collection</small></span><span className="more">···</span></div><div className="profile"><div className="avatar">R</div><span>Research workspace<small>Local preview</small></span><span className="more">⌄</span></div></div>
      </aside>

      <section className="main-area" id="overview">
        <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> Overview</div><div className="top-actions"><span className="saved">◉ &nbsp;All changes saved</span><button className="avatar small-avatar" aria-label="Account">R</button></div></header>
        <div className="content">
          <div className="eyebrow"><span className="eyebrow-dot"/> RESEARCH COLLECTION <span className="separator">/</span> 01</div>
          <div className="heading-row"><div><h1>LLM hallucination</h1><p className="subtitle">A clearer view of what the research actually says.</p></div><button className="outline-button" disabled title="Paper discovery is planned for the next milestone">＋ &nbsp;Add papers</button></div>

          <section className="question-card"><div className="question-top"><span className="spark">✳</span><div><div className="question-title">Ask your research</div><div className="question-subtitle">Answers grounded in your collection, with sources attached.</div></div><span className="beta">PREVIEW</span></div><textarea aria-label="Research question" placeholder="e.g. Which approaches have reduced hallucinations in retrieval-augmented language models?" disabled/><div className="question-bottom"><span className="source-note">◉ &nbsp;Citations appear alongside every answer</span><button className="ask-button" disabled>Ask question <span>↗</span></button></div></section>

          <div className="section-heading"><div><h2>Collection overview</h2><p>A snapshot of the evidence you have gathered.</p></div><button className="text-button" disabled>View library <span>→</span></button></div>
          <div className="stat-grid"><article className="stat-card"><div className="stat-top"><span>PAPERS IN COLLECTION</span><span className="stat-icon">▤</span></div><div className="stat-value">—</div><div className="stat-caption">Paper discovery comes next</div></article><article className="stat-card"><div className="stat-top"><span>FULL TEXT AVAILABLE</span><span className="stat-icon">▧</span></div><div className="stat-value">—</div><div className="stat-caption">Full text and abstract records will be labeled</div></article><article className="stat-card"><div className="stat-top"><span>EVIDENCE COVERAGE</span><span className="stat-icon">◉</span></div><div className="stat-value pending">Not yet assessed</div><div className="stat-caption">Coverage needs a paper collection</div></article></div>

          <div className="lower-grid"><section className="panel focus-panel"><div className="panel-heading"><div><h2>Research focus</h2><p>Questions guiding this collection</p></div><span className="focus-icon">◎</span></div><div className="focus-question"><span className="focus-number">01</span><span>Which methods help reduce factual hallucinations in large language models?</span><span className="arrow">↗</span></div><div className="focus-question muted-question"><span className="focus-number">02</span><span>When do retrieval-based approaches succeed or fall short?</span><span className="arrow">↗</span></div><button className="add-focus" disabled>＋ &nbsp;Add a research question</button></section>
            <section className="panel readiness-panel"><div className="panel-heading"><div><h2>Workspace readiness</h2><p>Services connected to this preview</p></div><span className="ready-icon">✓</span></div><div className="readiness-row"><span className="service-icon api-icon">A</span><span className="service-name">Research API<small>FastAPI service</small></span><span className={`status-pill ${health ? "online" : "offline"}`}><i/> {health ? "Connected" : "Offline"}</span></div><div className="readiness-row"><span className="service-icon db-icon">▤</span><span className="service-name">Paper collection<small>Storage not configured</small></span><span className="status-pill planned">Planned</span></div><div className="honesty-note"><span>ⓘ</span><span>No papers have been analyzed yet. This workspace will only show evidence after sources are added.</span></div></section></div>
          <footer><span>Evidence Desk <span className="footer-dot">·</span> Research, with receipts.</span><span>Designed for careful reading</span></footer>
        </div>
      </section>
    </main>
  );
}
