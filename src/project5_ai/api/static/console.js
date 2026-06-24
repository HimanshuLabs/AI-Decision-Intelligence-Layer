(() => {
  "use strict";

  const RETRIEVE_ENDPOINT = "/retrieve";
  const ANSWER_ENDPOINT = "/answer";
  const INDEX_SUMMARY_ENDPOINT = "/index/summary";

  const form = document.getElementById("retrieval-form");
  const queryInput = document.getElementById("query");
  const modeSelect = document.getElementById("mode");
  const topKInput = document.getElementById("top_k");
  const minScoreInput = document.getElementById("min_score");
  const rerankInput = document.getElementById("rerank");
  const providerSelect = document.getElementById("llm_provider");

  const runButton = document.getElementById("run-retrieval");
  const clearButton = document.getElementById("clear-console");
  const answerButton = document.getElementById("generate-answer");
  const refreshIndexButton = document.getElementById("refresh-index-summary");

  const statusBadge = document.getElementById("status-badge");
  const answerStatusBadge = document.getElementById("answer-status");
  const consoleMessage = document.getElementById("console-message");
  const requestSummary = document.getElementById("request-summary");

  const answerState = document.getElementById("answer-state");
  const answerContent = document.getElementById("answer-content");
  const answerMetadata = document.getElementById("answer-metadata");

  const evidenceState = document.getElementById("evidence-state");
  const evidenceList = document.getElementById("evidence-list");
  const evidenceCount = document.getElementById("evidence-count");
  const indexSummary = document.getElementById("index-summary");

  const filterNames = [
    "source_project",
    "source_system",
    "source_entity",
    "domain_tag",
    "schema_version",
    "security_classification",
    "event_timestamp_start",
    "event_timestamp_end",
  ];

  const state = {
    busy: false,
    lastSuccessfulRetrieval: null,
    answerEvidence: [],
  };

  function createElement(tagName, className, textContent) {
    const element = document.createElement(tagName);

    if (className) {
      element.className = className;
    }

    if (textContent !== undefined && textContent !== null) {
      element.textContent = String(textContent);
    }

    return element;
  }

  function firstDefined(...values) {
    for (const value of values) {
      if (
        value !== null &&
        value !== undefined &&
        String(value).trim() !== ""
      ) {
        return value;
      }
    }

    return "—";
  }

  function setBadge(element, kind, label) {
    element.className = `status-badge ${kind}`;
    element.textContent = label;
  }

  function setStatus(kind, label) {
    setBadge(statusBadge, kind, label);
  }

  function setAnswerStatus(kind, label) {
    setBadge(answerStatusBadge, kind, label);
  }

  function setMessage(kind, message) {
    consoleMessage.className = `console-message ${kind || ""}`.trim();
    consoleMessage.textContent = message;
  }

  function updateControls() {
    runButton.disabled = state.busy;
    clearButton.disabled = state.busy;
    answerButton.disabled = state.busy || !state.lastSuccessfulRetrieval;
    providerSelect.disabled = state.busy;
    refreshIndexButton.disabled = state.busy;
  }

  function setBusy(isBusy) {
    state.busy = isBusy;
    updateControls();
  }

  function setEvidenceCount(count) {
    evidenceCount.textContent = `${count} ${count === 1 ? "record" : "records"}`;
  }

  function clearEvidence() {
    evidenceList.replaceChildren();
    evidenceState.textContent =
      "Run a retrieval query to inspect evidence, scores, and source lineage.";
    setEvidenceCount(0);
  }

  function clearAnswer() {
    state.answerEvidence = [];
    answerContent.replaceChildren(
      document.createTextNode("No grounded answer has been requested."),
    );
    answerMetadata.replaceChildren();
    answerState.textContent =
      "Run successful evidence retrieval before requesting an answer.";
    setAnswerStatus("neutral", "Awaiting evidence");
  }

  function buildFilters() {
    const filters = {};

    for (const filterName of filterNames) {
      const input = document.getElementById(filterName);
      const value = input.value.trim();

      if (value) {
        filters[filterName] = value;
      }
    }

    return filters;
  }

  function buildRetrievalPayload() {
    const query = queryInput.value.trim();

    if (!query) {
      throw new Error("Question is required.");
    }

    const topK = Number.parseInt(topKInput.value, 10);

    if (!Number.isInteger(topK) || topK < 1 || topK > 50) {
      throw new Error("Top-k must be an integer between 1 and 50.");
    }

    const payload = {
      query,
      top_k: topK,
      mode: modeSelect.value,
      filters: buildFilters(),
      rerank: rerankInput.checked,
      debug: false,
    };

    const minimumScoreText = minScoreInput.value.trim();

    if (minimumScoreText) {
      const minimumScore = Number(minimumScoreText);

      if (
        !Number.isFinite(minimumScore) ||
        minimumScore < 0 ||
        minimumScore > 1
      ) {
        throw new Error("Minimum score must be between 0 and 1.");
      }

      payload.min_score = minimumScore;
    }

    return payload;
  }

  function buildAnswerPayload() {
    if (!state.lastSuccessfulRetrieval) {
      throw new Error("Run successful evidence retrieval before generating an answer.");
    }

    return {
      ...state.lastSuccessfulRetrieval,
      debug: false,
      include_evidence: true,
      llm_provider: providerSelect.value,
    };
  }

  function summarizeResponse(payload, stage) {
    return {
      stage,
      request: {
        query: payload.query,
        mode: payload.mode,
        top_k: payload.top_k,
        min_score: payload.min_score ?? null,
        rerank: payload.rerank,
        filters: payload.filters,
        llm_provider: payload.llm_provider ?? null,
      },
      response: {
        status: payload.response.status ?? null,
        total_results: payload.response.total_results ?? null,
        answer_status: payload.response.answer_status ?? null,
        evidence_count: payload.response.evidence_count ?? null,
        provider_name: payload.response.provider_name ?? null,
        request_id: payload.response.request_id ?? null,
        trace_id: payload.response.trace_id ?? null,
      },
    };
  }

  function renderRequestSummary(requestPayload, responsePayload, stage) {
    requestSummary.textContent = JSON.stringify(
      summarizeResponse(
        {
          ...requestPayload,
          response: responsePayload,
        },
        stage,
      ),
      null,
      2,
    );
  }

  function citationFor(record) {
    return record && typeof record.citation === "object" && record.citation
      ? record.citation
      : {};
  }

  function metadataFor(record) {
    return record && typeof record.metadata === "object" && record.metadata
      ? record.metadata
      : {};
  }

  function evidenceValue(record, fieldName) {
    const citation = citationFor(record);
    const metadata = metadataFor(record);

    return firstDefined(citation[fieldName], metadata[fieldName]);
  }

  function appendDetailItem(container, label, value) {
    const term = createElement("dt", null, label);
    const description = createElement("dd", null, value);

    container.append(term, description);
  }

  function appendLineageItem(container, label, value) {
    const item = createElement("div", "lineage-item");
    item.append(
      createElement("span", "lineage-label", label),
      createElement("span", "lineage-value", value),
    );
    container.append(item);
  }

  function citationIndex(label) {
    const match = /^\[(\d+)\]$/.exec(label);

    if (!match) {
      return null;
    }

    const index = Number.parseInt(match[1], 10) - 1;
    return Number.isInteger(index) && index >= 0 ? index : null;
  }

  function citationLabelForEvidenceIndex(index, citations) {
    if (!Array.isArray(citations)) {
      return null;
    }

    for (const citation of citations) {
      if (citationIndex(citation) === index) {
        return citation;
      }
    }

    return null;
  }

  function renderEvidenceCard(record, index, citations) {
    const evidenceIndex = index - 1;
    const card = createElement("article", "evidence-card");
    const header = createElement("div", "evidence-card-header");
    const title = createElement("h3", null, `Evidence ${index}`);
    const cardMeta = createElement("div", "evidence-card-meta");
    const lineage = createElement("div", "lineage-grid");
    const citationLabel = citationLabelForEvidenceIndex(
      evidenceIndex,
      citations,
    );

    card.dataset.evidenceIndex = String(evidenceIndex);
    card.dataset.evidenceDocumentId = String(
      firstDefined(record.document_id, citationFor(record).document_id),
    );
    card.tabIndex = -1;

    header.append(title);

    if (citationLabel) {
      header.append(createElement("span", "citation-badge", citationLabel));
    }

    cardMeta.append(
      createElement("span", "score-chip", `Score ${Number(record.score).toFixed(4)}`),
      createElement(
        "span",
        "score-chip",
        `Rerank ${record.rerank_score === null || record.rerank_score === undefined
          ? "—"
          : Number(record.rerank_score).toFixed(4)}`,
      ),
    );

    const evidenceText = createElement(
      "p",
      "evidence-text",
      record.text || "—",
    );

    appendLineageItem(
      lineage,
      "Source project",
      evidenceValue(record, "source_project"),
    );
    appendLineageItem(
      lineage,
      "Source system",
      evidenceValue(record, "source_system"),
    );
    appendLineageItem(
      lineage,
      "Source entity",
      evidenceValue(record, "source_entity"),
    );
    appendLineageItem(
      lineage,
      "Source record ID",
      evidenceValue(record, "source_record_id"),
    );
    appendLineageItem(
      lineage,
      "Event timestamp",
      evidenceValue(record, "event_timestamp"),
    );
    appendLineageItem(
      lineage,
      "Schema version",
      evidenceValue(record, "schema_version"),
    );
    appendLineageItem(
      lineage,
      "Domain tag",
      evidenceValue(record, "domain_tag"),
    );
    appendLineageItem(
      lineage,
      "Chunk hash",
      evidenceValue(record, "chunk_hash"),
    );
    appendLineageItem(
      lineage,
      "Stable evidence ID",
      firstDefined(record.document_id, citationFor(record).document_id),
    );

    if (
      record.rerank_explanation &&
      typeof record.rerank_explanation === "object"
    ) {
      appendLineageItem(
        lineage,
        "Rerank details",
        JSON.stringify(record.rerank_explanation),
      );
    }

    card.append(header, cardMeta, evidenceText, lineage);
    return card;
  }

  function renderEvidence(payload, citations = []) {
    const results = Array.isArray(payload.results) ? payload.results : [];

    evidenceList.replaceChildren();
    setEvidenceCount(results.length);

    if (payload.status === "empty" || results.length === 0) {
      evidenceState.textContent =
        "No evidence cards were returned. Adjust the query, mode, score threshold, or metadata filters.";
      return;
    }

    const fragment = document.createDocumentFragment();

    results.forEach((record, index) => {
      fragment.append(renderEvidenceCard(record, index + 1, citations));
    });

    evidenceList.append(fragment);
    evidenceState.textContent =
      `Retrieved ${results.length} evidence ${results.length === 1 ? "record" : "records"}.`;
  }

  function focusEvidenceForCitation(label) {
    const index = citationIndex(label);

    if (index === null || index >= state.answerEvidence.length) {
      return;
    }

    const card = document.querySelector(
      `[data-evidence-index="${String(index)}"]`,
    );

    if (!card) {
      return;
    }

    card.classList.remove("evidence-highlight");
    void card.offsetWidth;
    card.classList.add("evidence-highlight");
    card.focus({ preventScroll: true });
    card.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function renderAnswerText(answer, citations) {
    answerContent.replaceChildren();

    const safeAnswer = typeof answer === "string" && answer.trim()
      ? answer
      : "No grounded answer returned.";
    const allowedCitations = new Set(
      Array.isArray(citations)
        ? citations.filter((citation) => typeof citation === "string")
        : [],
    );

    for (const segment of safeAnswer.split(/(\[\d+\])/g)) {
      if (!segment) {
        continue;
      }

      const index = citationIndex(segment);

      if (
        allowedCitations.has(segment) &&
        index !== null &&
        index < state.answerEvidence.length
      ) {
        const button = createElement("button", "citation-link", segment);
        button.type = "button";
        button.addEventListener("click", () => focusEvidenceForCitation(segment));
        answerContent.append(button);
      } else {
        answerContent.append(document.createTextNode(segment));
      }
    }
  }

  function renderAnswerMetadata(payload) {
    answerMetadata.replaceChildren();

    appendDetailItem(
      answerMetadata,
      "Provider",
      firstDefined(payload.provider_name, providerSelect.value),
    );
    appendDetailItem(
      answerMetadata,
      "Model",
      firstDefined(payload.model_name, "—"),
    );
    appendDetailItem(
      answerMetadata,
      "Model version",
      firstDefined(payload.model_version, "—"),
    );
    appendDetailItem(
      answerMetadata,
      "Prompt version",
      firstDefined(payload.prompt_version, "—"),
    );
    appendDetailItem(
      answerMetadata,
      "Evidence count",
      firstDefined(payload.evidence_count, 0),
    );
    appendDetailItem(
      answerMetadata,
      "Citations",
      Array.isArray(payload.citations) && payload.citations.length
        ? payload.citations.join(", ")
        : "None",
    );
    appendDetailItem(
      answerMetadata,
      "Generation latency",
      payload.generation_latency_ms === null ||
      payload.generation_latency_ms === undefined
        ? "—"
        : `${Number(payload.generation_latency_ms).toFixed(2)} ms`,
    );
    appendDetailItem(
      answerMetadata,
      "Finish reason",
      firstDefined(payload.finish_reason, "—"),
    );
  }

  function renderAnswer(payload) {
    const answerStatus = payload.answer_status || "error";

    if (answerStatus === "ok") {
      setAnswerStatus("success", "Grounded answer");
      answerState.textContent =
        "Answer generated from the returned evidence. Select a citation to focus its evidence card.";
    } else if (answerStatus === "insufficient_evidence") {
      setAnswerStatus("warning", "Insufficient evidence");
      answerState.textContent =
        "The answer service found insufficient usable evidence and did not claim a result.";
    } else {
      setAnswerStatus("error", "Answer error");
      answerState.textContent =
        "The answer service returned an error state. Inspect the request summary.";
    }

    renderAnswerText(payload.answer, payload.citations);
    renderAnswerMetadata(payload);
  }

  function appendIndexItem(container, label, value) {
    const item = createElement("div", "index-item");
    item.append(
      createElement("span", "index-label", label),
      createElement("span", "index-value", value),
    );
    container.append(item);
  }

  function renderIndexSummary(payload) {
    indexSummary.replaceChildren();

    const grid = createElement("div", "index-summary-grid");

    appendIndexItem(grid, "Status", firstDefined(payload.status));
    appendIndexItem(grid, "Index name", firstDefined(payload.index_name));
    appendIndexItem(grid, "Backend", firstDefined(payload.backend));
    appendIndexItem(grid, "Collection", firstDefined(payload.collection_name));
    appendIndexItem(grid, "Index version", firstDefined(payload.index_version));
    appendIndexItem(
      grid,
      "Document count",
      firstDefined(payload.document_count, 0),
    );
    appendIndexItem(
      grid,
      "Vector count",
      firstDefined(payload.vector_count, 0),
    );
    appendIndexItem(
      grid,
      "Embedding dimension",
      firstDefined(payload.embedding_dimension),
    );
    appendIndexItem(
      grid,
      "Vector dtype",
      firstDefined(payload.vector_dtype),
    );
    appendIndexItem(
      grid,
      "Embedding model",
      firstDefined(payload.embedding_model),
    );
    appendIndexItem(
      grid,
      "Embedding version",
      firstDefined(payload.embedding_model_version),
    );
    appendIndexItem(
      grid,
      "Index input hash",
      firstDefined(payload.input_sha256),
    );
    appendIndexItem(
      grid,
      "Index updated at",
      firstDefined(payload.index_updated_at),
    );
    appendIndexItem(
      grid,
      "Watermark schema",
      firstDefined(payload.watermark_state_version),
    );
    appendIndexItem(
      grid,
      "Watermarks updated at",
      firstDefined(payload.watermarks_updated_at),
    );
    appendIndexItem(
      grid,
      "High-watermark count",
      firstDefined(payload.high_watermark_count, 0),
    );

    indexSummary.append(grid);

    const highWatermarks =
      payload.high_watermarks && typeof payload.high_watermarks === "object"
        ? Object.entries(payload.high_watermarks)
        : [];

    if (highWatermarks.length) {
      const section = createElement("div", "watermark-list");
      section.append(createElement("h3", null, "High watermarks"));

      for (const [source, watermark] of highWatermarks) {
        const item = createElement("p", null);
        item.append(
          createElement("strong", null, `${source}: `),
          document.createTextNode(String(watermark)),
        );
        section.append(item);
      }

      indexSummary.append(section);
    }
  }

  function apiErrorMessage(payload, statusCode) {
    if (payload && Array.isArray(payload.detail)) {
      const messages = payload.detail
        .map((item) => item && item.msg)
        .filter((message) => typeof message === "string");

      if (messages.length) {
        return `Request failed (${statusCode}): ${messages.join("; ")}`;
      }
    }

    if (payload && typeof payload.detail === "string") {
      return `Request failed (${statusCode}): ${payload.detail}`;
    }

    return `Request failed with HTTP ${statusCode}.`;
  }

  async function fetchJson(endpoint, payload) {
    const options = {
      method: payload === undefined ? "GET" : "POST",
      headers: {
        Accept: "application/json",
      },
    };

    if (payload !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(payload);
    }

    const response = await fetch(endpoint, options);
    const rawText = await response.text();

    let responsePayload = {};

    if (rawText) {
      try {
        responsePayload = JSON.parse(rawText);
      } catch {
        responsePayload = { detail: rawText };
      }
    }

    if (!response.ok) {
      throw new Error(apiErrorMessage(responsePayload, response.status));
    }

    return responsePayload;
  }

  async function runRetrieval() {
    let requestPayload;

    try {
      requestPayload = buildRetrievalPayload();
    } catch (error) {
      state.lastSuccessfulRetrieval = null;
      state.answerEvidence = [];
      clearAnswer();
      clearEvidence();
      setStatus("error", "Validation error");
      setMessage("error", error.message);
      updateControls();
      return;
    }

    state.lastSuccessfulRetrieval = null;
    state.answerEvidence = [];
    clearAnswer();
    setBusy(true);
    setStatus("neutral", "Retrieving");
    setMessage("", "Retrieving evidence from the local index…");

    try {
      const responsePayload = await fetchJson(
        RETRIEVE_ENDPOINT,
        requestPayload,
      );

      renderEvidence(responsePayload);
      renderRequestSummary(requestPayload, responsePayload, "retrieve");

      if (
        responsePayload.status === "ok" &&
        Array.isArray(responsePayload.results) &&
        responsePayload.results.length > 0
      ) {
        state.lastSuccessfulRetrieval = requestPayload;
        setStatus("success", "Evidence ready");
        setAnswerStatus("neutral", "Evidence ready");
        answerState.textContent =
          "Evidence is ready. Choose a provider and request a grounded answer.";
        setMessage(
          "success",
          `Retrieved ${responsePayload.results.length} evidence record(s).`,
        );
      } else {
        setStatus("warning", "No evidence");
        setAnswerStatus("warning", "Insufficient evidence");
        answerState.textContent =
          "No usable evidence is available, so answer generation remains disabled.";
        setMessage(
          "warning",
          "Insufficient evidence from the current index for this query and filter set.",
        );
      }
    } catch (error) {
      clearEvidence();
      setStatus("error", "Retrieval error");
      setAnswerStatus("error", "Answer unavailable");
      answerState.textContent =
        "Answer generation remains disabled because retrieval did not complete.";
      setMessage("error", error.message);
    } finally {
      setBusy(false);
    }
  }

  async function generateAnswer() {
    let requestPayload;

    try {
      requestPayload = buildAnswerPayload();
    } catch (error) {
      setAnswerStatus("error", "Answer unavailable");
      answerState.textContent = error.message;
      return;
    }

    setBusy(true);
    setAnswerStatus("neutral", "Generating");
    answerState.textContent =
      "Retrieving evidence again with the same controls, then generating grounded output.";

    try {
      const responsePayload = await fetchJson(ANSWER_ENDPOINT, requestPayload);

      state.answerEvidence = Array.isArray(responsePayload.results)
        ? responsePayload.results
        : [];

      renderEvidence(responsePayload, responsePayload.citations);
      renderAnswer(responsePayload);
      renderRequestSummary(requestPayload, responsePayload, "answer");

      if (responsePayload.answer_status === "ok") {
        setStatus("success", "Answer ready");
        setMessage(
          "success",
          "Grounded answer generated from the returned evidence.",
        );
      } else if (responsePayload.answer_status === "insufficient_evidence") {
        setStatus("warning", "Insufficient evidence");
        setMessage(
          "warning",
          "The answer service returned insufficient evidence rather than an unsupported claim.",
        );
      } else {
        setStatus("error", "Answer error");
        setMessage("error", "The answer service returned an error state.");
      }
    } catch (error) {
      setStatus("error", "Answer error");
      setAnswerStatus("error", "Answer error");
      answerState.textContent =
        "Answer generation failed. Retrieval evidence remains available for inspection.";
      setMessage("error", error.message);
    } finally {
      setBusy(false);
    }
  }

  async function refreshIndexSummary() {
    refreshIndexButton.disabled = true;
    indexSummary.textContent = "Refreshing safe index metadata…";

    try {
      const payload = await fetchJson(INDEX_SUMMARY_ENDPOINT);
      renderIndexSummary(payload);
    } catch (error) {
      indexSummary.textContent = `Unable to load safe index metadata: ${error.message}`;
    } finally {
      refreshIndexButton.disabled = state.busy;
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void runRetrieval();
  });

  answerButton.addEventListener("click", () => {
    void generateAnswer();
  });

  clearButton.addEventListener("click", () => {
    form.reset();
    state.lastSuccessfulRetrieval = null;
    state.answerEvidence = [];
    clearEvidence();
    clearAnswer();
    requestSummary.textContent = "No retrieval request has run.";
    setStatus("neutral", "Ready");
    setMessage("", "");
    updateControls();
    queryInput.focus();
  });

  refreshIndexButton.addEventListener("click", () => {
    void refreshIndexSummary();
  });

  clearEvidence();
  clearAnswer();
  updateControls();
  void refreshIndexSummary();
})();
