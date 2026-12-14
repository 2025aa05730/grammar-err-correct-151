const inputEl = document.getElementById("input-text");
const modeSelect = document.getElementById("mode-select");
const btnCheck = document.getElementById("btn-check");
const btnCorrect = document.getElementById("btn-correct");
const btnClear = document.getElementById("btn-clear");
const btnCopy = document.getElementById("btn-copy");
const errBanner = document.getElementById("error-banner");
const summarySection = document.getElementById("summary-section");
const detailsSection = document.getElementById("details-section");
const correctedBox = document.getElementById("corrected-box");
const correctedOutput = document.getElementById("corrected-output");
const sentencesContainer = document.getElementById("sentences-container");
const categoriesList = document.getElementById("categories-list");
const healthPill = document.getElementById("health-pill");

function setError(msg) {
  if (!msg) {
    errBanner.textContent = "";
    errBanner.classList.add("hidden");
    return;
  }
  errBanner.textContent = msg;
  errBanner.classList.remove("hidden");
}

function setLoading(loading) {
  btnCheck.disabled = loading;
  btnCorrect.disabled = loading;
  btnCheck.textContent = loading ? "Working..." : "Detect Issues";
  btnCorrect.textContent = loading ? "Working..." : "Check Grammar";
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function buildInlineDiffHtml(original, corrected) {
  if (!corrected || original === corrected) {
    return escapeHtml(original);
  }
  const origTokens = original.trim().split(/\s+/);
  const corrTokens = corrected.trim().split(/\s+/);

  let prefix = 0;
  while (
    prefix < origTokens.length &&
    prefix < corrTokens.length &&
    origTokens[prefix] === corrTokens[prefix]
  ) {
    prefix++;
  }

  let suffix = 0;
  while (
    suffix < origTokens.length - prefix &&
    suffix < corrTokens.length - prefix &&
    origTokens[origTokens.length - 1 - suffix] === corrTokens[corrTokens.length - 1 - suffix]
  ) {
    suffix++;
  }

  const unchangedPrefix = origTokens.slice(0, prefix).map(escapeHtml).join(" ");
  const removedPart = origTokens.slice(prefix, origTokens.length - suffix).join(" ");
  const addedPart = corrTokens.slice(prefix, corrTokens.length - suffix).join(" ");
  const unchangedSuffix = origTokens.slice(origTokens.length - suffix).map(escapeHtml).join(" ");

  const parts = [];
  if (unchangedPrefix) parts.push(unchangedPrefix);
  if (removedPart) parts.push(`<del class="diff-del">${escapeHtml(removedPart)}</del>`);
  if (addedPart) parts.push(`<ins class="diff-ins">${escapeHtml(addedPart)}</ins>`);
  if (unchangedSuffix) parts.push(unchangedSuffix);

  return parts.join(" ");
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (res.ok && data.status === "ok") {
      healthPill.textContent = "API Ready";
      healthPill.classList.add("health-ok");
    } else {
      healthPill.textContent = "API Degraded";
      healthPill.classList.add("health-err");
    }
  } catch {
    healthPill.textContent = "API Offline";
    healthPill.classList.add("health-err");
  }
}

function renderResults(data, includeCorrected) {
  summarySection.classList.remove("hidden");
  detailsSection.classList.remove("hidden");

  document.getElementById("m-sentences").textContent = data.sentence_count ?? 0;
  document.getElementById("m-spelling").textContent = data.total_spelling_errors ?? 0;
  document.getElementById("m-grammar").textContent = data.total_grammar_errors ?? 0;

  categoriesList.innerHTML = "";
  const cats = data.categories || [];
  if (cats.length === 0) {
    const span = document.createElement("span");
    span.className = "tag tag-clean";
    span.textContent = "No issues detected";
    categoriesList.appendChild(span);
  } else {
    cats.forEach((c) => {
      const span = document.createElement("span");
      span.className = "tag";
      span.textContent = c;
      categoriesList.appendChild(span);
    });
  }

  if (includeCorrected && typeof data.corrected_text === "string") {
    correctedBox.classList.remove("hidden");
    btnCopy.classList.remove("hidden");
    correctedOutput.innerHTML = buildInlineDiffHtml(data.original_text || "", data.corrected_text);
  } else {
    correctedBox.classList.add("hidden");
    btnCopy.classList.add("hidden");
  }

  sentencesContainer.innerHTML = "";
  (data.sentences || []).forEach((s, idx) => {
    const card = document.createElement("div");
    card.className = "sent-card";

    const origDiv = document.createElement("div");
    origDiv.className = "sent-orig";
    origDiv.textContent = `${idx + 1}. ${s.original}`;
    card.appendChild(origDiv);

    if (includeCorrected && s.corrected) {
      const diffDiv = document.createElement("div");
      diffDiv.className = "sent-diff";
      diffDiv.innerHTML = `<strong>Inline Diff:</strong> ${buildInlineDiffHtml(s.original, s.corrected)}`;
      card.appendChild(diffDiv);

      const corrDiv = document.createElement("div");
      corrDiv.className = "sent-corr";
      corrDiv.textContent = `Corrected: ${s.corrected}`;
      card.appendChild(corrDiv);
    }

    (s.spelling_errors || []).forEach((sp) => {
      const div = document.createElement("div");
      div.className = "issue-item";
      const suggs = (sp.suggestions || []).slice(0, 3).map((x) => x.candidate).join(", ");
      const reason = sp.explanation || `Spelling suggestion '${sp.corrected_word}' replaces '${sp.original_word}' (confidence: ${sp.confidence}).`;
      div.innerHTML = `<span class="issue-badge">Spelling error</span> <strong>${escapeHtml(sp.original_word)}</strong> → <strong>${escapeHtml(sp.corrected_word)}</strong>: ${escapeHtml(reason)}${suggs ? ` <em>(Candidates: ${escapeHtml(suggs)})</em>` : ""}`;
      card.appendChild(div);
    });

    (s.grammar_errors || []).forEach((gr) => {
      const div = document.createElement("div");
      div.className = "issue-item";
      const fixText = gr.suggested_text ? ` → <strong>${escapeHtml(gr.suggested_text)}</strong>` : " (removed)";
      div.innerHTML = `<span class="issue-badge issue-grammar">${escapeHtml(gr.error_category || "Grammar")}</span> <strong>${escapeHtml(gr.error_text || gr.original_span || "")}</strong>${fixText}: ${escapeHtml(gr.explanation || "")}`;
      card.appendChild(div);
    });

    if (!(s.spelling_errors || []).length && !(s.grammar_errors || []).length) {
      const div = document.createElement("div");
      div.className = "issue-item";
      div.textContent = "No spelling or grammar issues found in this sentence.";
      card.appendChild(div);
    }

    sentencesContainer.appendChild(card);
  });
}

async function callEndpoint(endpoint, includeCorrected) {
  setError("");
  const text = inputEl.value;
  if (!text.trim()) {
    setError("Please enter some text before running a check or correction.");
    return;
  }
  const mode = modeSelect ? modeSelect.value : "both";
  setLoading(true);
  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, mode }),
    });
    const data = await res.json();
    if (!res.ok) {
      setError(data.error || `Request failed with status ${res.status}.`);
      return;
    }
    renderResults(data, includeCorrected);
  } catch (err) {
    setError(`Network error: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

btnCheck.addEventListener("click", () => callEndpoint("/check", false));
btnCorrect.addEventListener("click", () => callEndpoint("/correct", true));

btnClear.addEventListener("click", () => {
  inputEl.value = "";
  setError("");
  summarySection.classList.add("hidden");
  detailsSection.classList.add("hidden");
});

btnCopy.addEventListener("click", async () => {
  const txt = correctedOutput.textContent || "";
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    btnCopy.textContent = "Copied!";
    setTimeout(() => (btnCopy.textContent = "Copy Corrected Text"), 1500);
  } catch {
    setError("Could not copy to clipboard automatically.");
  }
});

document.querySelectorAll(".btn-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    inputEl.value = chip.getAttribute("data-sample") || "";
    setError("");
  });
});

checkHealth();
