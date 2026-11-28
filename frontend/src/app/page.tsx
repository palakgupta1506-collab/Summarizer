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
  processing_status: "not_started" | "processing" | "processed" | "needs_ocr" | "error";
  processing_error: string | null;
  page_count: number | null;
  pages_needing_ocr: number[];
  document_metadata: Record<string, string>;
  embedding_status: "not_configured" | "available" | "error";
  embedding_error: string | null;
};
type SearchResponse = { papers: Paper[]; provider_errors: Record<string, string>; providers_searched: string[] };
type LibraryResponse = { papers: Paper[] };
type PassageHit = {
  passage_id: string;
  paper_id: string;
  paper_title: string;
  page_number: number;
  page_label: string | null;
  section_heading: string | null;
  chunk_index: number;
  text: string;
  score: number;
  pdf_url: string | null;
  source_url: string | null;
};
type PassageSearchResponse = { query: string; results: PassageHit[]; semantic_available: boolean; warnings: string[] };
type EvidenceClaim = { text: string; claim_type: "finding" | "interpretation" | "speculation"; citation_ids: string[] };
type PaperFinding = { paper_id: string; claims: EvidenceClaim[] };
type EvidenceCitation = {
  citation_id: string; passage_id: string; paper_id: string; paper_title: string;
  authors: string[]; publication_year: number | null; page_number: number | null;
  section_heading: string | null; source_type: "pdf_passage" | "abstract";
  exact_text: string; pdf_url: string | null; source_url: string | null;
};
type AnswerResponse = {
  question: string; status: "grounded" | "abstract_based" | "insufficient_evidence";
  retrieval_mode: "hybrid" | "keyword" | "abstract_keyword" | "none";
  individual_findings: PaperFinding[]; overall_evidence: EvidenceClaim[];
  agreements: EvidenceClaim[]; disagreements: EvidenceClaim[]; limitations: EvidenceClaim[];
  citations: EvidenceCitation[]; verification_status: "complete" | "unavailable" | "not_applicable";
  verifications: ClaimVerification[]; warnings: string[];
};
type SourceAssessment = { source_passage_id: string; classification: "Supported" | "Partially supported" | "Unsupported" | "Contradicted" | "Insufficient evidence"; explanation: string; confidence_score: null };
type ClaimVerification = { claim_text: string; claim_type: EvidenceClaim["claim_type"]; citation_ids: string[]; classification: SourceAssessment["classification"]; explanation: string; source_assessments: SourceAssessment[] };
type ComparisonField = { value: string; source_passage_id: string | null; citation_id: string | null; page_number: number | null; supporting_quote: string | null };
type PaperComparison = { paper_id: string; title: string; authors: string[]; publication_year: number | null; source_url: string | null; fields: Record<string, ComparisonField> };
type EvidenceStrength = { rating: "Strong" | "Moderate" | "Limited" | "Insufficient" | null; status: "evaluated" | "unavailable"; reasons: string[]; factors: Record<string, string>; disclaimer: string };
type ComparabilityNote = { paper_ids: string[]; note: string; citation_ids: string[] };
type EvidenceAnalysisResponse = { answer: AnswerResponse; evidence_strength: EvidenceStrength; paper_comparisons: PaperComparison[]; comparison_status: "complete" | "unavailable" | "not_applicable"; comparability_notes: ComparabilityNote[]; warnings: string[] };
type ResearchGap = { gap_type: string; title: string; description: string; scope: "current_collection"; paper_ids: string[]; citation_ids: string[]; limitation: string };
type PaperRelationship = { source_paper_id: string; target_paper_id: string; relation_type: string; explanation: string; basis: string; citation_ids: string[] };
type PaperRecommendation = { paper: Paper; relevance_score: number; reasons: string[]; code: { status: "reported_in_source" | "not_verified"; url: string | null; citation_id: string | null } };
type ResearchIntelligenceResponse = { question: string; answer: AnswerResponse; analysis: EvidenceAnalysisResponse; gaps: ResearchGap[]; relationships: PaperRelationship[]; recommendations: PaperRecommendation[]; literature_review_markdown: string; draft_notice: string; recommendation_warnings: string[] };
type MetricBlock = { accuracy?: number; macro_f1?: number; precision_macro?: number; recall_macro?: number; per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }>; confusion_matrix?: { labels: string[]; rows_true_columns_predicted: number[][] } };
type MLExperimentDashboard = { experiment_status: "planned" | "completed" | string; training_ran: boolean; training_progress: number | null; dataset: Record<string, unknown>; pair_counts: Record<string, number>; claim_counts: Record<string, number>; class_counts: Record<string, Record<string, number>>; class_imbalance: Record<string, { majority_to_minority_ratio: number | null; class_shares: Record<string, number> }>; leakage_check: Record<string, unknown>; config: Record<string, unknown>; trained_model: { name?: string; architecture?: string; training_seconds?: number; validation_metrics?: MetricBlock; held_out_test_metrics?: MetricBlock }; simple_baseline: { name?: string; held_out_test_metrics?: MetricBlock }; llm_baseline: { status?: string; reason?: string; metrics?: MetricBlock }; runtime_model_available: boolean; evaluator_mode: string; warnings: string[] };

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

function PaperCard({ paper, saved, busy, onAdd, onRemove, onProcess }: {
  paper: Paper; saved: boolean; busy: boolean; onAdd: () => void; onRemove: () => void; onProcess?: () => void;
}) {
  const fullTextLabel = paper.provider === "upload"
    ? paper.processing_status === "processed" ? `Text extracted · ${paper.page_count ?? 0} pages`
      : paper.processing_status === "needs_ocr" ? "Some pages need OCR"
        : paper.processing_status === "error" ? "Processing failed"
          : paper.processing_status === "processing" ? "Processing PDF…" : "PDF processing pending"
    : paper.full_text_available ? "Full text available" : "Abstract only";
  return (
    <article className="paper-card">
      <div className="paper-card-top">
        <span className="provider-tag">{paper.provider === "upload" ? "YOUR UPLOAD" : paper.providers.join(" + ").toUpperCase()}</span>
        <span className={`availability ${paper.processing_status === "error" || paper.processing_status === "needs_ocr" ? "processing-problem" : paper.full_text_available ? "has-full-text" : "abstract-only"}`}><i />{fullTextLabel}</span>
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
        <div className="paper-actions">
          {onProcess && <button className="process-action" onClick={onProcess} disabled={busy}>{busy ? "Processing…" : "Retry processing"}</button>}
          {saved ? <button className="saved-action" onClick={onRemove} disabled={busy}>{busy ? "Working…" : "Remove from library"}</button> : <button className="add-paper-button" onClick={onAdd} disabled={busy}>{busy ? "Adding…" : "＋ Add to library"}</button>}
        </div>
      </div>
      {paper.processing_error && <p className="processing-error" role="status">{paper.processing_error}</p>}
      {paper.embedding_error && <p className="processing-note" role="status">PDF text is available for keyword search; semantic indexing failed: {paper.embedding_error}</p>}
      {paper.provider === "upload" && paper.processing_status === "processed" && paper.embedding_status === "not_configured" && <p className="processing-note">Keyword searchable. Configure OPENAI_API_KEY and reprocess to create semantic embeddings.</p>}
    </article>
  );
}

function ClaimText({ claim, citations, verifications }: { claim: EvidenceClaim; citations: EvidenceCitation[]; verifications: ClaimVerification[] }) {
  const citationNumbers = new Map(citations.map((citation, index) => [citation.citation_id, index + 1]));
  const verification = verifications.find((item) => item.claim_text === claim.text && item.citation_ids.join("|") === claim.citation_ids.join("|"));
  return <div className="answer-claim-wrap"><p className="answer-claim"><span className={`claim-type claim-${claim.claim_type}`}>{claim.claim_type}</span>{claim.text} <span className="claim-citations">{claim.citation_ids.map((id) => {
    const number = citationNumbers.get(id);
    return number ? <a key={id} href={`#answer-source-${encodeURIComponent(id)}`} aria-label={`Open citation ${number}`}>[{number}]</a> : null;
  })}</span></p>{verification && <details className="claim-verification"><summary className={`verification-status status-${verification.classification.replaceAll(" ", "-").toLowerCase()}`}>{verification.classification} · Why?</summary><p>{verification.explanation}</p>{verification.source_assessments.map((source) => <div className="source-verdict" key={source.source_passage_id}><a href={`#answer-source-${encodeURIComponent(source.source_passage_id)}`}>{source.source_passage_id}</a><span>{source.classification}: {source.explanation}</span></div>)}</details>}</div>;
}

function CitationCard({ citation, number }: { citation: EvidenceCitation; number: number }) {
  const pdfHref = citation.pdf_url ? `${citation.pdf_url.startsWith("http") ? "" : apiBase}${citation.pdf_url}${citation.page_number ? `#page=${citation.page_number}` : ""}` : null;
  return <details className="answer-citation" id={`answer-source-${encodeURIComponent(citation.citation_id)}`}>
    <summary><span className="citation-number">[{number}]</span><span><strong>{citation.paper_title}</strong><small>{citation.authors.length ? citation.authors.join(", ") : "Authors unavailable"}{citation.publication_year ? ` · ${citation.publication_year}` : ""} · {citation.page_number ? `PDF page ${citation.page_number}` : "Abstract · no PDF page"}</small></span><span className="citation-expand">View source</span></summary>
    <blockquote>{citation.exact_text}</blockquote>
    <div className="citation-links">{citation.source_url && <a href={citation.source_url} target="_blank" rel="noreferrer">Original paper ↗</a>}{pdfHref && <a href={pdfHref} target="_blank" rel="noreferrer">{citation.page_number ? `Open PDF at page ${citation.page_number} ↗` : "Open PDF ↗"}</a>}</div>
  </details>;
}

function ResearchReview({ analysis }: { analysis: EvidenceAnalysisResponse }) {
  const strength = analysis.evidence_strength;
  return <section className="evidence-evaluation-section">
    {analysis.warnings.map((warning) => <div className="answer-warning" key={warning}>{warning}</div>)}
    <div className="evaluation-heading"><div><span>RESEARCH EVIDENCE REVIEW</span><h3>Evidence strength</h3></div><strong className={`strength-badge strength-${strength.rating?.toLowerCase() ?? "unavailable"}`}>{strength.rating ?? "Not evaluated"}</strong></div>
    <p className="strength-disclaimer">{strength.disclaimer}</p>
    <ul className="strength-reasons">{strength.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
    {!!analysis.comparability_notes.length && <div className="comparability-notes"><h4>Can these studies be compared?</h4>{analysis.comparability_notes.map((note, index) => <p key={`${note.paper_ids.join("-")}-${index}`}>{note.note}{note.citation_ids.map((id) => <a key={id} href={`#answer-source-${encodeURIComponent(id)}`}> [source]</a>)}</p>)}</div>}
    <div className="comparison-heading"><h3>Paper comparison</h3><span>Each reported field links to its source passage. Missing details stay “Not reported”.</span></div>
    {analysis.comparison_status === "unavailable" && <div className="answer-warning">Comparison extraction is unavailable; no study details were filled in.</div>}
    {analysis.paper_comparisons.length > 0 && <div className="comparison-table-scroll"><table className="comparison-table"><thead><tr><th>Paper</th><th>Objective</th><th>Method / approach</th><th>Model</th><th>Dataset</th><th>Sample / population</th><th>Metrics</th><th>Key result</th><th>Limitations</th></tr></thead><tbody>{analysis.paper_comparisons.map((paper) => <tr key={paper.paper_id}><th scope="row"><strong>{paper.title}</strong><small>{paper.authors.length ? paper.authors.join(", ") : "Authors unavailable"}{paper.publication_year ? ` · ${paper.publication_year}` : " · Year unavailable"}</small>{paper.source_url && <a href={paper.source_url} target="_blank" rel="noreferrer">Original paper ↗</a>}</th>{["research_objective", "method", "model", "dataset", "sample_or_population", "evaluation_metrics", "key_result", "limitations"].map((field) => { const value = paper.fields[field]; return <td key={field}><span>{value?.value ?? "Not reported"}</span>{value?.citation_id && value.supporting_quote && <a className="comparison-source" href={`#answer-source-${encodeURIComponent(value.citation_id)}`} title={value.supporting_quote}>Source · {value.page_number ? `page ${value.page_number}` : "abstract"}</a>}</td>;})}</tr>)}</tbody></table></div>}
  </section>;
}

function ConfusionMatrix({ metrics, title }: { metrics?: MetricBlock; title: string }) {
  const matrix = metrics?.confusion_matrix;
  if (!matrix) return null;
  return <div className="experiment-matrix-wrap"><h4>{title}</h4><table className="experiment-matrix"><thead><tr><th>Actual ↓ / Predicted →</th>{matrix.labels.map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{matrix.rows_true_columns_predicted.map((row, index) => <tr key={matrix.labels[index]}><th>{matrix.labels[index]}</th>{row.map((value, column) => <td key={`${index}-${column}`}>{value}</td>)}</tr>)}</tbody></table></div>;
}

function MLExperimentPanel({ data, loading, error }: { data: MLExperimentDashboard | null; loading: boolean; error: string }) {
  if (loading) return <section className="ml-experiment-panel"><p className="answer-loading"><span className="loading-dot"/> Loading experiment record…</p></section>;
  if (error) return <section className="ml-experiment-panel"><p className="answer-warning">ML experiment status could not be loaded: {error}</p></section>;
  if (!data) return null;
  const trained = data.trained_model.held_out_test_metrics;
  const baseline = data.simple_baseline.held_out_test_metrics;
  const llm = data.llm_baseline.metrics;
  const metric = (value: number | undefined) => value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
  const statusText = data.training_ran ? "Experiment completed · training ran" : "Planned · no completed run recorded";
  return <section className="ml-experiment-panel" id="ml-experiment">
    <div className="ml-experiment-header"><div><span className="answer-kicker">MACHINE LEARNING EXPERIMENT</span><h2>Scientific claim verification</h2><p>Measured results from SciFact held-out data. A completed experiment is shown separately from a model artifact available for live answers.</p></div><span className={`experiment-state ${data.training_ran ? "experiment-complete" : "experiment-planned"}`}>{statusText}</span></div>
    {data.warnings.map((warning) => <p className="answer-warning" key={warning}>{warning}</p>)}
    <div className="experiment-runtime"><strong>Runtime evaluator:</strong> mode <code>{data.evaluator_mode}</code> · trained artifact {data.runtime_model_available ? "available" : "not installed"}. In auto mode, a missing/unusable artifact uses the existing LLM evaluator when credentials are configured.</div>
    <div className="experiment-stats"><article><span>Dataset</span><strong>{String(data.dataset.dataset ?? "SciFact")}</strong><small>SHA-pinned official release archive</small></article><article><span>Claim/evidence pairs</span><strong>{Object.entries(data.pair_counts).map(([key, value]) => `${key} ${value}`).join(" · ") || "Not run"}</strong><small>Claims: {Object.entries(data.claim_counts).map(([key, value]) => `${key} ${value}`).join(" · ") || "Not recorded"}</small></article><article><span>Leakage checks</span><strong>{data.leakage_check.claim_ids_disjoint && data.leakage_check.document_ids_disjoint ? "Claim and paper IDs separated" : "Not confirmed"}</strong><small>Official unlabeled test set excluded from scoring</small></article></div>
    <div className="experiment-comparison"><h3>Held-out comparison</h3><div className="experiment-table-scroll"><table><thead><tr><th>Model</th><th>Status</th><th>Accuracy</th><th>Macro precision</th><th>Macro recall</th><th>Macro F1</th></tr></thead><tbody>
      <tr><th>{data.simple_baseline.name ?? "Majority baseline"}</th><td>{baseline ? "Evaluated" : "Not run"}</td><td>{metric(baseline?.accuracy)}</td><td>{metric(baseline?.precision_macro)}</td><td>{metric(baseline?.recall_macro)}</td><td>{metric(baseline?.macro_f1)}</td></tr>
      <tr><th>{data.trained_model.name ?? "SciFact classifier"}</th><td>{trained ? "Evaluated" : "Not run"}</td><td>{metric(trained?.accuracy)}</td><td>{metric(trained?.precision_macro)}</td><td>{metric(trained?.recall_macro)}</td><td>{metric(trained?.macro_f1)}</td></tr>
      <tr><th>Existing LLM evaluator</th><td>{data.llm_baseline.status ?? "Not run"}{data.llm_baseline.reason ? ` · ${data.llm_baseline.reason}` : ""}</td><td>{metric(llm?.accuracy)}</td><td>{metric(llm?.precision_macro)}</td><td>{metric(llm?.recall_macro)}</td><td>{metric(llm?.macro_f1)}</td></tr>
    </tbody></table></div></div>
    {data.class_counts.test && <div className="experiment-imbalance"><h3>Test-set class balance</h3><div>{Object.entries(data.class_counts.test).map(([label, count]) => <span key={label}><strong>{count}</strong> {label}</span>)}</div><small>Majority-to-minority ratio: {data.class_imbalance.test?.majority_to_minority_ratio?.toFixed(2) ?? "—"}. Accuracy can hide weak minority-class performance; compare macro F1 and each class score.</small></div>}
    {trained && <><ConfusionMatrix metrics={trained} title="Trained model · held-out test confusion matrix"/><div className="experiment-class-f1"><h3>Per-class held-out metrics</h3>{Object.entries(trained.per_class ?? {}).map(([label, values]) => <div key={label}><strong>{label}</strong><span>F1 {metric(values.f1)} · Precision {metric(values.precision)} · Recall {metric(values.recall)} · n={values.support}</span></div>)}</div></>}
    {data.config && <details className="experiment-config"><summary>Reproducibility configuration</summary><pre>{JSON.stringify(data.config, null, 2)}</pre><p>Validation metrics are reported for model inspection; hyperparameters are fixed in the committed config and were not selected using the held-out test set.</p></details>}
    <p className="experiment-note">This classifier is an experimental abstract-level pair model, not a proof checker. Predictions are not calibrated. Fine-tuned SciBERT and the manually reviewed 150-example set were not run/collected in this environment.</p>
  </section>;
}

function RelationshipMap({ relationships, comparisons }: { relationships: PaperRelationship[]; comparisons: PaperComparison[] }) {
  const [selected, setSelected] = useState<string | null>(null);
  const ids = Array.from(new Set(relationships.flatMap((item) => [item.source_paper_id, item.target_paper_id])));
  const x = (index: number) => 50 + (index * 600) / Math.max(ids.length - 1, 1);
  const y = (index: number) => index % 2 ? 235 : 105;
  const colors: Record<string, string> = { similar_objective: "#72947b", similar_method: "#8e9b69", shared_dataset: "#7991a0", agreement: "#4f8b64", contradiction: "#bd7469", different_conditions: "#b18d5c" };
  const selectedPaper = comparisons.find((item) => item.paper_id === selected);
  return <div className="relationship-map-wrap">
    {ids.length > 0 ? <svg className="relationship-map" viewBox="0 0 700 310" role="img" aria-label="Map of evidence-supported relationships between papers">
      {relationships.map((edge, index) => { const first = ids.indexOf(edge.source_paper_id); const second = ids.indexOf(edge.target_paper_id); return <g key={`${edge.relation_type}-${index}`}><line x1={x(first)} y1={y(first)} x2={x(second)} y2={y(second)} stroke={colors[edge.relation_type] ?? "#89958d"} strokeWidth="2" strokeOpacity=".65"><title>{edge.relation_type.replaceAll("_", " ")}: {edge.explanation}</title></line></g>; })}
      {ids.map((id, index) => <g key={id} role="button" tabIndex={0} aria-label={`Select ${comparisons.find((item) => item.paper_id === id)?.title ?? id}`} onClick={() => setSelected(id)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") setSelected(id); }} className={`relationship-node ${selected === id ? "node-selected" : ""}`}><circle cx={x(index)} cy={y(index)} r="21"/><text x={x(index)} y={y(index) + 4} textAnchor="middle">{index + 1}</text><text className="relationship-node-title" x={x(index)} y={y(index) + 38} textAnchor="middle">{(comparisons.find((item) => item.paper_id === id)?.title ?? id).slice(0, 28)}</text></g>)}
    </svg> : <p className="intelligence-empty">No source-verified relationships were found in these passages. Shared topic alone is not treated as agreement.</p>}
    <div className="relationship-legend">{Object.entries(colors).map(([key, color]) => <span key={key}><i style={{ backgroundColor: color }}/>{key.replaceAll("_", " ")}</span>)}</div>
    {selectedPaper && <p className="selected-paper-note">Selected: <strong>{selectedPaper.title}</strong></p>}
    <div className="relationship-explanations">{relationships.filter((item) => !selected || item.source_paper_id === selected || item.target_paper_id === selected).map((item, index) => <article key={`${item.source_paper_id}-${item.target_paper_id}-${item.relation_type}-${index}`}><strong>{item.relation_type.replaceAll("_", " ")}</strong><p>{item.explanation}</p><div>{item.citation_ids.map((id) => <a key={id} href={`#answer-source-${encodeURIComponent(id)}`}>Open source passage ↗</a>)}</div></article>)}</div>
  </div>;
}

function ResearchIntelligencePanel({ data, busy, error, onSubmit, question, setQuestion, yearFrom, setYearFrom, yearTo, setYearTo, fullTextOnly, setFullTextOnly, codeOnly, setCodeOnly, method, setMethod, onExport }: {
  data: ResearchIntelligenceResponse | null; busy: boolean; error: string; onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  question: string; setQuestion: (value: string) => void; yearFrom: string; setYearFrom: (value: string) => void;
  yearTo: string; setYearTo: (value: string) => void; fullTextOnly: boolean; setFullTextOnly: (value: boolean) => void;
  codeOnly: boolean; setCodeOnly: (value: boolean) => void; method: string; setMethod: (value: string) => void; onExport: () => void;
}) {
  return <section className="intelligence-dashboard" id="intelligence">
    <div className="intelligence-header"><div><span className="answer-kicker">COLLECTION INTELLIGENCE</span><h2>Find gaps and research connections</h2><p>Analysis is limited to indexed evidence in your library. Gaps describe this collection, not the whole field.</p></div><span className="intelligence-mark">⌘</span></div>
    <form className="intelligence-form" onSubmit={onSubmit}>
      <label htmlFor="intelligence-question">RESEARCH QUESTION</label><textarea id="intelligence-question" value={question} onChange={(event) => setQuestion(event.target.value)} maxLength={2000} placeholder="What evidence gaps remain for retrieval-based hallucination reduction?"/>
      <div className="intelligence-filters"><label>From year<input type="number" min="1900" max="2100" value={yearFrom} onChange={(event) => setYearFrom(event.target.value)} placeholder="Any"/></label><label>To year<input type="number" min="1900" max="2100" value={yearTo} onChange={(event) => setYearTo(event.target.value)} placeholder="Any"/></label><label>Method contains<input value={method} onChange={(event) => setMethod(event.target.value)} placeholder="e.g. retrieval"/></label><label className="intelligence-check"><input type="checkbox" checked={fullTextOnly} onChange={(event) => setFullTextOnly(event.target.checked)}/> Full text available</label><label className="intelligence-check"><input type="checkbox" checked={codeOnly} onChange={(event) => setCodeOnly(event.target.checked)}/> Paper reports code link</label><button className="ask-button" type="submit" disabled={busy}>{busy ? "Analyzing collection…" : "Analyze research"}<span>✦</span></button></div>
    </form>
    {error && <div className="answer-alert" role="alert"><strong>Research analysis unavailable</strong><span>{error}</span></div>}
    {busy && <div className="answer-loading" role="status"><span className="loading-dot"/> Reviewing indexed studies and discovering related papers…</div>}
    {data && <div className="intelligence-results">
      {data.recommendation_warnings.map((warning) => <div className="answer-warning" key={warning}>{warning}</div>)}
      <section className="intel-section"><div className="intel-title"><span>01</span><div><h3>Research gaps in this collection</h3><p>Each suggestion is linked to supporting evidence and carries a scope limitation.</p></div></div>
        {data.gaps.length ? <div className="gap-grid">{data.gaps.map((gap, index) => <article className="gap-card" key={`${gap.gap_type}-${index}`}><span className="gap-type">{gap.gap_type.replaceAll("_", " ")}</span><h4>{gap.title}</h4><p>{gap.description}</p><small>{gap.limitation}</small><div>{gap.citation_ids.map((id) => <a key={id} href={`#answer-source-${encodeURIComponent(id)}`}>Evidence ↗</a>)}</div></article>)}</div> : <p className="intelligence-empty">No grounded gap suggestions were found for the returned evidence.</p>}
      </section>
      <section className="intel-section"><div className="intel-title"><span>02</span><div><h3>Paper recommendations</h3><p>Live results ranked by question-term overlap; filters shown above. Code links are shown only when indexed paper text cites a repository URL.</p></div></div>
        {data.recommendations.length ? <div className="recommendation-list">{data.recommendations.map((item) => <article key={item.paper.paper_id}><div><span className="recommendation-score">{Math.round(item.relevance_score * 100)}% term overlap</span><h4>{item.paper.title}</h4><p>{item.paper.authors.length ? item.paper.authors.join(", ") : "Authors unavailable"}{item.paper.publication_year ? ` · ${item.paper.publication_year}` : " · Year unavailable"}</p><ul>{item.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul></div><div className="recommendation-links">{item.paper.source_url && <a href={item.paper.source_url} target="_blank" rel="noreferrer">Original paper ↗</a>}{item.paper.pdf_url && <a href={item.paper.pdf_url} target="_blank" rel="noreferrer">PDF ↗</a>}{item.code.status === "reported_in_source" && item.code.url ? <a href={item.code.url} target="_blank" rel="noreferrer">Repository link in paper ↗</a> : <span>Code link not found</span>}</div></article>)}</div> : <p className="intelligence-empty">No discovery results matched the question and selected filters.</p>}
      </section>
      <section className="intel-section"><div className="intel-title"><span>03</span><div><h3>Research relationship map</h3><p>Edges are based on cited paper fields or independently verified cross-paper claims.</p></div></div><RelationshipMap relationships={data.relationships} comparisons={data.analysis.paper_comparisons}/></section>
      <section className="intel-section conflict-section"><div className="intel-title"><span>04</span><div><h3>Study conflicts and conditions</h3><p>Documented explanations are kept separate from possible interpretations.</p></div></div>
        {data.answer.disagreements.length ? data.answer.disagreements.map((claim, index) => {
          const citedPaperIds = Array.from(new Set(claim.citation_ids.map((id) => data.answer.citations.find((item) => item.citation_id === id)?.paper_id).filter((id): id is string => Boolean(id))));
          const studies = data.analysis.paper_comparisons.filter((paper) => citedPaperIds.includes(paper.paper_id));
          return <article className="conflict-card" key={`${index}-${claim.text}`}><strong>Reported disagreement</strong><p>{claim.text}</p><div>{claim.citation_ids.map((id) => <a key={id} href={`#answer-source-${encodeURIComponent(id)}`}>Source passage ↗</a>)}</div>
            <div className="conflict-studies">{studies.map((paper) => <section key={paper.paper_id}><h4>{paper.title}</h4>{["method", "model", "dataset", "sample_or_population", "evaluation_metrics", "limitations"].map((key) => { const field = paper.fields[key]; return <p key={key}><strong>{key.replaceAll("_", " ")}:</strong> {field?.value ?? "Not reported"}{field?.citation_id && <a href={`#answer-source-${encodeURIComponent(field.citation_id)}`}> · source page {field.page_number ?? "n/a"}</a>}</p>;})}</section>)}</div>
            <small>Reported methods, conditions, and limitations above are not assumed to explain the disagreement. Any causal explanation needs explicit support in the papers.</small></article>;
        }) : <p className="intelligence-empty">No source-verified disagreement was returned for this question.</p>}
        {data.analysis.comparability_notes.map((note, index) => <article className="condition-note" key={`conditions-${index}`}><p>{note.note}</p><div>{note.citation_ids.map((id) => <a key={id} href={`#answer-source-${encodeURIComponent(id)}`}>Source passage ↗</a>)}</div><small>Possible explanations require explicit support in the papers; this analysis does not infer causes from different setups.</small></article>)}
      </section>
      <section className="intel-section export-section"><div className="intel-title"><span>05</span><div><h3>Editable literature review draft</h3><p>{data.draft_notice}</p></div></div><button type="button" className="outline-button" onClick={onExport}>↓ &nbsp;Download Markdown draft</button><details><summary>Preview draft</summary><pre>{data.literature_review_markdown}</pre></details></section>
    </div>}
  </section>;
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
  const [passageQuery, setPassageQuery] = useState("");
  const [passageResults, setPassageResults] = useState<PassageHit[]>([]);
  const [passagesSearched, setPassagesSearched] = useState(false);
  const [passageSearching, setPassageSearching] = useState(false);
  const [passageSearchError, setPassageSearchError] = useState("");
  const [passageWarnings, setPassageWarnings] = useState<string[]>([]);
  const [semanticAvailable, setSemanticAvailable] = useState(false);
  const [researchQuestion, setResearchQuestion] = useState("");
  const [answerBusy, setAnswerBusy] = useState(false);
  const [answerError, setAnswerError] = useState("");
  const [answer, setAnswer] = useState<AnswerResponse | null>(null);
  const [evidenceAnalysis, setEvidenceAnalysis] = useState<EvidenceAnalysisResponse | null>(null);
  const [retrievalLimit, setRetrievalLimit] = useState(12);
  const [questionHistory, setQuestionHistory] = useState<string[]>([]);
  const [mlDashboard, setMlDashboard] = useState<MLExperimentDashboard | null>(null);
  const [mlDashboardLoading, setMlDashboardLoading] = useState(true);
  const [mlDashboardError, setMlDashboardError] = useState("");
  const [intelligenceQuestion, setIntelligenceQuestion] = useState("");
  const [intelligenceBusy, setIntelligenceBusy] = useState(false);
  const [intelligenceError, setIntelligenceError] = useState("");
  const [intelligence, setIntelligence] = useState<ResearchIntelligenceResponse | null>(null);
  const [recommendationYearFrom, setRecommendationYearFrom] = useState("");
  const [recommendationYearTo, setRecommendationYearTo] = useState("");
  const [recommendationMethod, setRecommendationMethod] = useState("");
  const [recommendationFullTextOnly, setRecommendationFullTextOnly] = useState(false);
  const [recommendationCodeOnly, setRecommendationCodeOnly] = useState(false);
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

  useEffect(() => {
    fetch(`${apiBase}/api/v1/ml-experiment`)
      .then(async (response) => { if (!response.ok) throw new Error(await readError(response)); return response.json() as Promise<MLExperimentDashboard>; })
      .then(setMlDashboard)
      .catch((error: Error) => setMlDashboardError(error.message))
      .finally(() => setMlDashboardLoading(false));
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

  async function processPaper(paper: Paper) {
    setBusyId(paper.paper_id);
    setLibraryError("");
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/library/${encodeURIComponent(paper.paper_id)}/process`, { method: "POST" });
      if (!response.ok) throw new Error(await readError(response));
      const updated = await response.json() as Paper;
      setLibrary((current) => current.map((item) => item.paper_id === updated.paper_id ? updated : item));
    } catch (error) { setLibraryError(error instanceof Error ? error.message : "PDF processing failed."); }
    finally { setBusyId(null); }
  }

  async function searchPassages(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = passageQuery.trim();
    if (!trimmed) { setPassageSearchError("Enter words to find in extracted PDF passages."); return; }
    setPassageSearching(true); setPassagesSearched(true); setPassageSearchError(""); setPassageWarnings([]); setPassageResults([]); setSemanticAvailable(false);
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/passages/search?q=${encodeURIComponent(trimmed)}&limit=20`);
      if (!response.ok) throw new Error(await readError(response));
      const data = await response.json() as PassageSearchResponse;
      setPassageResults(data.results); setPassageWarnings(data.warnings); setSemanticAvailable(data.semantic_available);
    } catch (error) { setPassageSearchError(error instanceof Error ? error.message : "Passage search failed."); }
    finally { setPassageSearching(false); }
  }

  async function askResearchQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = researchQuestion.trim();
    if (!question) { setAnswerError("Enter a research question."); return; }
    setAnswerBusy(true); setAnswerError(""); setAnswer(null); setEvidenceAnalysis(null);
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/evidence-analysis`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, retrieval_limit: retrievalLimit }),
      });
      if (!response.ok) throw new Error(await readError(response));
      const data = await response.json() as EvidenceAnalysisResponse;
      setAnswer(data.answer); setEvidenceAnalysis(data);
      setQuestionHistory((current) => [question, ...current.filter((item) => item !== question)].slice(0, 5));
    } catch (error) { setAnswerError(error instanceof Error ? error.message : "Evidence-based answer could not be generated."); }
    finally { setAnswerBusy(false); }
  }

  async function analyzeCollection(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = intelligenceQuestion.trim();
    if (!question) { setIntelligenceError("Enter a research question to analyze the collection."); return; }
    if (recommendationYearFrom && recommendationYearTo && Number(recommendationYearFrom) > Number(recommendationYearTo)) {
      setIntelligenceError("The starting year must be earlier than the ending year."); return;
    }
    setIntelligenceBusy(true); setIntelligenceError(""); setIntelligence(null);
    try {
      const response = await fetch(`${apiBase}/api/v1/papers/research-intelligence`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question, retrieval_limit: retrievalLimit,
          year_from: recommendationYearFrom ? Number(recommendationYearFrom) : null,
          year_to: recommendationYearTo ? Number(recommendationYearTo) : null,
          full_text_only: recommendationFullTextOnly, code_only: recommendationCodeOnly,
          method: recommendationMethod.trim() || null,
        }),
      });
      if (!response.ok) throw new Error(await readError(response));
      const data = await response.json() as ResearchIntelligenceResponse;
      setIntelligence(data); setAnswer(data.answer); setEvidenceAnalysis(data.analysis);
      setQuestionHistory((current) => [question, ...current.filter((item) => item !== question)].slice(0, 5));
    } catch (error) { setIntelligenceError(error instanceof Error ? error.message : "Research intelligence could not be generated."); }
    finally { setIntelligenceBusy(false); }
  }

  function exportLiteratureReview() {
    if (!intelligence) return;
    const blob = new Blob([intelligence.literature_review_markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a"); anchor.href = url; anchor.download = "literature-review-draft.md";
    document.body.appendChild(anchor); anchor.click(); anchor.remove(); URL.revokeObjectURL(url);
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
          <MLExperimentPanel data={mlDashboard} loading={mlDashboardLoading} error={mlDashboardError}/>
          <ResearchIntelligencePanel data={intelligence} busy={intelligenceBusy} error={intelligenceError} onSubmit={analyzeCollection} question={intelligenceQuestion} setQuestion={setIntelligenceQuestion} yearFrom={recommendationYearFrom} setYearFrom={setRecommendationYearFrom} yearTo={recommendationYearTo} setYearTo={setRecommendationYearTo} fullTextOnly={recommendationFullTextOnly} setFullTextOnly={setRecommendationFullTextOnly} codeOnly={recommendationCodeOnly} setCodeOnly={setRecommendationCodeOnly} method={recommendationMethod} setMethod={setRecommendationMethod} onExport={exportLiteratureReview}/>
          <section className="answer-workspace" aria-labelledby="answer-heading">
            <div className="answer-workspace-heading"><div><span className="answer-kicker">EVIDENCE DESK</span><h2 id="answer-heading">Ask a research question</h2><p>Answers use retrieved passages from your library and show the exact source text behind each claim.</p></div><span className="answer-mark">✳</span></div>
            <form className="answer-form" onSubmit={askResearchQuestion}>
              <label htmlFor="research-question">YOUR QUESTION</label>
              <textarea id="research-question" value={researchQuestion} onChange={(event) => setResearchQuestion(event.target.value)} placeholder="What approaches have researchers used to reduce hallucinations in language models?" maxLength={2000}/>
              <div className="answer-form-footer"><label htmlFor="retrieval-limit">Evidence passages <select id="retrieval-limit" value={retrievalLimit} onChange={(event) => setRetrievalLimit(Number(event.target.value))}><option value={6}>6</option><option value={12}>12</option><option value={20}>20</option><option value={40}>40</option></select></label><span>Only library evidence is used; no evidence means no generated answer.</span><button className="ask-button" type="submit" disabled={answerBusy}>{answerBusy ? "Reviewing evidence…" : "Answer from papers"}<span>✦</span></button></div>
            </form>
            {answerError && <div className="answer-alert" role="alert"><strong>Answer unavailable</strong><span>{answerError}</span></div>}
            {answerBusy && <div className="answer-loading" role="status"><span className="loading-dot"/> Searching papers and preparing a cited answer…</div>}
            {answer && <section className="answer-result" aria-live="polite">
              {answer.warnings.map((warning) => <div className="answer-warning" key={warning}>{warning}</div>)}
              {answer.status !== "insufficient_evidence" && <div className={`verification-banner ${answer.verification_status === "complete" ? "verification-done" : "verification-pending"}`}><strong>{answer.verification_status === "complete" ? "Claim support reviewed" : "Claim support not verified"}</strong><span>{answer.verification_status === "complete" ? "Each citation was assessed against its claim. Evaluator confidence is not calibrated; inspect the linked text." : "The answer is traceable, but no Supported/Unsupported label has been assigned."}</span></div>}
              {answer.status === "insufficient_evidence" ? <div className="answer-insufficient"><strong>There isn’t enough evidence in this library to answer.</strong><span>Try adding or processing relevant full-text PDFs. No general-knowledge answer was generated.</span></div> : <>
                {answer.status === "abstract_based" && <div className="abstract-banner"><strong>Abstract-based answer</strong><span>Only matching abstracts were available. Full-text findings and page-level passages were not retrieved.</span></div>}
                <div className="answer-section-block"><div className="answer-section-title"><span>A</span><div><h3>Individual paper findings</h3><p>What each cited paper reports in the retrieved evidence.</p></div></div>
                  {answer.individual_findings.length ? answer.individual_findings.map((finding) => {
                    const citation = answer.citations.find((item) => item.paper_id === finding.paper_id);
                    return <article className="finding-card" key={finding.paper_id}><h4>{citation?.paper_title ?? finding.paper_id}</h4><div className="finding-meta">{citation?.authors.join(", ") || "Authors unavailable"}{citation?.publication_year ? ` · ${citation.publication_year}` : ""}</div>{finding.claims.map((claim, index) => <ClaimText key={`${finding.paper_id}-${index}`} claim={claim} citations={answer.citations} verifications={answer.verifications}/>)}</article>;
                  }) : <p className="answer-empty-note">No individual-paper claims passed citation matching.</p>}
                </div>
                <div className="answer-section-block overall-block"><div className="answer-section-title"><span>B</span><div><h3>Overall evidence</h3><p>What this retrieved collection supports, with differences and limits.</p></div></div>
                  {answer.overall_evidence.map((claim, index) => <ClaimText key={`overall-${index}`} claim={claim} citations={answer.citations} verifications={answer.verifications}/>)}
                  {!!answer.agreements.length && <div className="evidence-subsection agreement-subsection"><h4>Findings that agree</h4>{answer.agreements.map((claim, index) => <ClaimText key={`agreement-${index}`} claim={claim} citations={answer.citations} verifications={answer.verifications}/>)}</div>}
                  {!!answer.disagreements.length && <div className="evidence-subsection"><h4>Findings that disagree</h4>{answer.disagreements.map((claim, index) => <ClaimText key={`difference-${index}`} claim={claim} citations={answer.citations} verifications={answer.verifications}/>)}</div>}
                  {!!answer.limitations.length && <div className="evidence-subsection"><h4>Limitations and uncertainty</h4>{answer.limitations.map((claim, index) => <ClaimText key={`limit-${index}`} claim={claim} citations={answer.citations} verifications={answer.verifications}/>)}</div>}
                  {!answer.overall_evidence.length && <p className="answer-empty-note">The retrieved excerpts did not support a collection-level conclusion.</p>}
                </div>
                <div className="citation-list"><div className="citation-list-heading"><h3>Source passages</h3><span>IDs matched to retrieved records; inspect the exact text below.</span></div>{answer.citations.map((citation, index) => <CitationCard key={citation.citation_id} citation={citation} number={index + 1}/>)}</div>
                {evidenceAnalysis && <ResearchReview analysis={evidenceAnalysis}/>}
              </>}
            </section>}
            {!!questionHistory.length && <div className="question-history"><span>RECENT QUESTIONS</span>{questionHistory.map((question) => <button key={question} onClick={() => setResearchQuestion(question)} type="button">{question}</button>)}</div>}
          </section>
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
            <div className="paper-list">{library.map((paper) => <PaperCard key={`library:${paper.paper_id}`} paper={paper} saved busy={busyId === paper.paper_id} onAdd={() => addPaper(paper)} onRemove={() => removePaper(paper)} onProcess={paper.provider === "upload" && (paper.processing_status === "error" || paper.processing_status === "not_started") ? () => processPaper(paper) : undefined} />)}</div>
          </section>

          <section className="passage-section" id="passages"><div className="section-heading"><div><h2>Search extracted passages</h2><p>Find relevant text across processed papers and open each PDF at its cited page.</p></div><span className={`search-mode ${semanticAvailable ? "semantic-on" : "keyword-mode"}`}>{semanticAvailable ? "HYBRID SEARCH" : "KEYWORD SEARCH"}</span></div>
            <form className="search-card passage-search-card" onSubmit={searchPassages}>
              <label htmlFor="passage-query">WORDS OR QUESTION</label>
              <div className="search-row"><span className="search-icon">⌕</span><input id="passage-query" value={passageQuery} onChange={(event) => setPassageQuery(event.target.value)} placeholder="e.g. How did the authors evaluate retrieval accuracy?"/><button className="ask-button" type="submit" disabled={passageSearching}>{passageSearching ? "Searching…" : "Search passages"}<span>⌕</span></button></div>
            </form>
            {passageSearching && <div className="state-card passage-state"><span className="loading-dot"/> Searching indexed passages…</div>}
            {passageSearchError && <div className="state-card error-state passage-state" role="alert"><strong>Passage search failed</strong><span>{passageSearchError}</span></div>}
            {!passageSearching && passageWarnings.map((warning) => <div className="provider-warning" key={warning}>{warning}</div>)}
            {!passageSearching && passagesSearched && !passageSearchError && passageResults.length === 0 && <div className="state-card passage-state"><strong>No passages found</strong><span>Upload and process a text-based PDF, then try different words. Scanned pages need OCR, which is not available yet.</span></div>}
            {!passageSearching && passageResults.length > 0 && <div className="passage-results">{passageResults.map((hit) => {
              const paper = library.find((item) => item.paper_id === hit.paper_id);
              const pdfHref = hit.pdf_url ? `${hit.pdf_url.startsWith("http") ? "" : apiBase}${hit.pdf_url}#page=${hit.page_number}` : null;
              return <article className="passage-hit" key={hit.passage_id}><div className="passage-hit-top"><strong>{hit.paper_title}</strong><span>PDF page {hit.page_number}{hit.page_label && hit.page_label !== String(hit.page_number) ? ` · label ${hit.page_label}` : ""}</span></div>
                {hit.section_heading && <div className="passage-section-name">{hit.section_heading}</div>}
                <p>{hit.text}</p>
                <div className="passage-hit-footer"><span>{paper?.uploaded_filename ?? "Source passage"}</span><div>{hit.source_url && <a href={hit.source_url} target="_blank" rel="noreferrer">Original source ↗</a>}{pdfHref && <a href={pdfHref} target="_blank" rel="noreferrer">Open PDF at page {hit.page_number} ↗</a>}</div></div>
              </article>;
            })}</div>}
          </section>

          <footer><span>Evidence Desk <span className="footer-dot">·</span> Research, with receipts.</span><span>Source links are preserved with every saved record</span></footer>
        </div>
      </section>
    </main>
  );
}
