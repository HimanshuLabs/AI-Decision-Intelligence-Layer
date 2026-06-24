(() => {
  "use strict";

  const RETRIEVE_ENDPOINT = "/retrieve";
  const FILTER_FIELDS = [
    "source_project",
    "source_system",
    "source_entity",
    "domain_tag",
    "schema_version",
    "security_classification",
    "event_timestamp_start",
    "event_timestamp_end",
  ];

  const form = document.getElementById("retrieval-form");
  const runButton = document.getElementById("run-retrieval");
  const clearButton = document.getElementById("clear-console");
  const statusChip = document.getElementById("console-status");
  const message = document.getElementById("console-message");
  const requestSummary = document.getElementById("request-summary");
  const evidenceState = document.getElementById("evidence-state");
  const evidenceList = document.getElementById("evidence-list");
  const evidenceCount = document.getElementById("evidence-count");

  let lastPayload = null;

  function byId(id) {
    return document.getElementById(id);
  }

  function asNonEmptyString(value) {
    return typeof value === "string" && value.trim() ? value.trim() : null;
  }

  function firstDefined(...values) {
    for (const value of values) {
      const normalized = asNonEmptyString(value);
      if (normalized) {
        return normalized;
      }
    }
    return "—";
  }

  function setStatus(kind, label) {
    statusChip.className = `status-chip status-${kind}`;
    statusChip.textContent = label;
  }

  function setMessage(kind, text) {
    message.className = `console-message message-${kind}`;
    message.textContent = text;
  }

  function setBusy(isBusy) {
    runButton.disabled = isBusy;
    clearButton.disabled = isBusy;
    runButton.textContent = isBusy ? "Retrieving…" : "Run retrieval";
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

  function renderRequestSummary(payload, response = null) {
    const summary = {
      request: payload,
      response: response
        ? {
            status: response.status ?? null,
            total_results: response.total_results ?? null,
            request_id: response.request_id ?? null,
            trace_id: response.trace_id ?? null,
            latency_ms: response.debug_trace?.latency_ms ?? null,
          }
        : null,
    };

    requestSummary.textContent = JSON.stringify(summary, null, 2);
  }

  function createElement(tagName, className = null, text = null) {
    const element = document.createElement(tagName);

    if (className) {
      element.className = className;
    }

    if (text !== null) {
      element.textContent = text;
    }

    return element;
  }

  function metadataFor(record) {
    return record && typeof record.metadata === "object" && record.metadata
      ? record.metadata
      : {};
  }

  function citationFor(record) {
    return record && typeof record.citation === "object" && record.citation
      ? record.citation
      : {};
  }

  function evidenceValue(record, fieldName) {
    const citation = citationFor(record);
    const metadata = metadataFor(record);

    return firstDefined(citation[fieldName], metadata[fieldName]);
  }

  function appendLineageItem(container, label, value) {
    const wrapper = createElement("div");
    const term = createElement("dt", null, label);
    const description = createElement("dd", null, value);

    wrapper.append(term, description);
    container.append(wrapper);
  }

  function formatScore(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(4) : "—";
  }

  function renderEvidenceCard(record, rank, payload) {
    const card = createElement("article", "evidence-card");
    const header = createElement("div", "evidence-card-header");
    const heading = createElement("div");
    const title = createElement("h3", null, `Rank ${rank}`);
    const identifier = createElement(
      "p",
      "panel-kicker",
      firstDefined(record.document_id),
    );
    const cardMeta = createElement("div", "evidence-card-meta");

    cardMeta.append(
      createElement("span", "score-pill", `Score ${formatScore(record.score)}`),
      createElement("span", "mode-pill", `Mode ${payload.mode}`),
    );

    heading.append(title, identifier);
    header.append(heading, cardMeta);

    const evidenceText = createElement("p", "evidence-text", record.text || "—");
    const lineage = createElement("dl", "lineage-grid");

    appendLineageItem(lineage, "Source project", evidenceValue(record, "source_project"));
    appendLineageItem(lineage, "Source system", evidenceValue(record, "source_system"));
    appendLineageItem(lineage, "Source entity", evidenceValue(record, "source_entity"));
    appendLineageItem(lineage, "Source record ID", evidenceValue(record, "source_record_id"));
    appendLineageItem(lineage, "Event timestamp", evidenceValue(record, "event_timestamp"));
    appendLineageItem(
      lineage,
      "Ingestion timestamp",
      firstDefined(metadataFor(record).ingestion_timestamp),
    );
    appendLineageItem(
      lineage,
      "Schema version",
      firstDefined(metadataFor(record).schema_version),
    );
    appendLineageItem(
      lineage,
      "Domain tag",
      firstDefined(metadataFor(record).domain_tag),
    );
    appendLineageItem(lineage, "Chunk hash", evidenceValue(record, "chunk_hash"));
    appendLineageItem(
      lineage,
      "Stable evidence ID",
      firstDefined(record.document_id, citationFor(record).document_id),
    );

    card.append(header, evidenceText, lineage);

    if (record.rerank_score !== null && record.rerank_score !== undefined) {
      const rerankBlock = createElement("div", "rerank-block");
      const rerankTitle = createElement(
        "h4",
        null,
        `Rerank score: ${formatScore(record.rerank_score)}`,
      );
      rerankBlock.append(rerankTitle);

      if (
        record.rerank_explanation &&
        typeof record.rerank_explanation === "object"
      ) {
        const details = createElement(
          "pre",
          "rerank-details",
          JSON.stringify(record.rerank_explanation, null, 2),
        );
        rerankBlock.append(details);
      }

      card.append(rerankBlock);
    }

    return card;
  }

  function renderEvidence(response, payload) {
    const results = Array.isArray(response.results) ? response.results : [];

    clearEvidence();
    renderRequestSummary(payload, response);

    if (response.status === "empty" || results.length === 0) {
      setStatus("success", "No evidence");
      setMessage(
        "success",
        "Insufficient evidence from the current index for this query and filter set.",
      );
      evidenceState.textContent =
        "No evidence cards were returned. Adjust the query, mode, score threshold, or metadata filters.";
      return;
    }

    const fragment = document.createDocumentFragment();

    results.forEach((record, index) => {
      fragment.append(renderEvidenceCard(record, index + 1, payload));
    });

    evidenceList.append(fragment);
    evidenceState.textContent =
      "Evidence cards are ordered by the retrieval response returned by the API.";
    setEvidenceCount(results.length);
    setStatus("success", "Evidence ready");
    setMessage(
      "success",
      `Retrieved ${results.length} evidence ${results.length === 1 ? "record" : "records"}.`,
    );
  }

  function buildPayload() {
    const query = byId("query").value.trim();

    if (!query) {
      throw new Error("A natural-language question is required.");
    }

    const topK = Number(byId("top_k").value);

    if (!Number.isInteger(topK) || topK < 1 || topK > 50) {
      throw new Error("Top-k must be a whole number from 1 through 50.");
    }

    const payload = {
      query,
      mode: byId("mode").value,
      top_k: topK,
      rerank: byId("rerank").checked,
      filters: {},
    };

    const rawMinScore = byId("min_score").value.trim();

    if (rawMinScore) {
      const minScore = Number(rawMinScore);

      if (!Number.isFinite(minScore) || minScore < 0 || minScore > 1) {
        throw new Error("Minimum score must be between 0 and 1.");
      }

      payload.min_score = minScore;
    }

    FILTER_FIELDS.forEach((fieldName) => {
      const value = byId(fieldName).value.trim();

      if (value) {
        payload.filters[fieldName] = value;
      }
    });

    return payload;
  }

  async function parseResponse(response) {
    const body = await response.text();

    if (!body) {
      return {};
    }

    try {
      return JSON.parse(body);
    } catch {
      return { raw_response: body };
    }
  }

  function describeServerError(payload) {
    if (payload && payload.detail) {
      return typeof payload.detail === "string"
        ? payload.detail
        : JSON.stringify(payload.detail);
    }

    if (payload && payload.raw_response) {
      return payload.raw_response;
    }

    return "The API returned an error without a readable response payload.";
  }

  async function submitRetrieval(event) {
    event.preventDefault();

    let payload;

    try {
      payload = buildPayload();
    } catch (error) {
      clearEvidence();
      setStatus("error", "Validation error");
      setMessage("error", error.message);
      return;
    }

    lastPayload = payload;
    clearEvidence();
    renderRequestSummary(payload);
    setBusy(true);
    setStatus("loading", "Retrieving");
    setMessage("success", "Calling the retrieval endpoint.");

    try {
      const response = await fetch(RETRIEVE_ENDPOINT, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const responsePayload = await parseResponse(response);

      if (!response.ok) {
        clearEvidence();

        if (response.status === 422) {
          setStatus("error", "Validation error");
          setMessage(
            "error",
            `The API rejected the request: ${describeServerError(responsePayload)}`,
          );
        } else {
          setStatus("error", "Server error");
          setMessage(
            "error",
            `Retrieval failed with HTTP ${response.status}: ${describeServerError(responsePayload)}`,
          );
        }

        renderRequestSummary(payload, responsePayload);
        return;
      }

      renderEvidence(responsePayload, payload);
    } catch (error) {
      clearEvidence();
      setStatus("error", "Network error");
      setMessage(
        "error",
        `The retrieval request could not reach the API: ${error.message}`,
      );
    } finally {
      setBusy(false);
    }
  }

  function resetConsole() {
    form.reset();
    lastPayload = null;
    clearEvidence();
    requestSummary.textContent = "No retrieval request has run.";
    setStatus("idle", "Ready");
    setMessage("", "");
  }

  form.addEventListener("submit", submitRetrieval);
  clearButton.addEventListener("click", resetConsole);

  resetConsole();
})();
