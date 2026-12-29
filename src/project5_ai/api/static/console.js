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

  const askButton = document.getElementById("ask-question");
  const exampleSelect = document.getElementById("example-question");
  const runButton = document.getElementById("run-retrieval");
  const clearButton = document.getElementById("clear-console");
  const answerButton = document.getElementById("generate-answer");
  const refreshIndexButton = document.getElementById("refresh-index-summary");

  const statusBadge = document.getElementById("status-badge");
  const answerStatusBadge = document.getElementById("answer-status");
  const consoleMessage = document.getElementById("console-message");
  const requestSummary = document.getElementById("request-summary");

  const answerState = document.getElementById("answer-state");
  const answerHint = document.getElementById("answer-hint");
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

  // The search settings of the page: what a request takes besides the question.
  const settingInputs = [
    modeSelect,
    topKInput,
    minScoreInput,
    rerankInput,
    ...filterNames.map((filterName) => document.getElementById(filterName)),
  ];

  const state = {
    busy: false,
    lastSuccessfulRetrieval: null,
    answerEvidence: [],
    // Whether the cards on the page came with an answer, not with a search alone.
    evidenceFromAnswer: false,
    // The question the evidence and the answer on the page belong to.
    shownQuery: null,
  };

  // The names the page shows for stored source values. This is a copy of
  // REPOSITORY_NAMES and IDENTIFIER_SEPARATORS in project5_ai/display_names.py;
  // tests/test_console_page.py checks that the copies are equal. Requests and
  // the data-evidence-document-id attribute keep the stored values.
  const REPOSITORY_NAMES = Object.freeze({
    project1: "Real-time-personalization-pipeline",
    project2: "Batch-Lakehouse-Marketing-Analytics",
    project3: "Batch-Lakehouse-Marketing-Analytics",
    project4: "ML-Pipeline-Anomaly-Detection",
  });
  const IDENTIFIER_SEPARATORS = "_.:-/";

  function escapeRegExp(text) {
    return text.replace(/[.*+?^${}()|[\]\\\-\/]/g, "\\$&");
  }

  // A value is replaced only where it is a whole part of an identifier: at the
  // start or the end, or next to a separator. The leading boundary is captured
  // and kept, the trailing one is a lookahead, so no lookbehind is needed.
  function wholePartPattern(values) {
    const separators = `[${escapeRegExp(IDENTIFIER_SEPARATORS)}]`;
    const alternatives = [...values]
      .sort((first, second) => second.length - first.length)
      .map(escapeRegExp)
      .join("|");

    return new RegExp(`(^|${separators})(${alternatives})(?=$|${separators})`, "g");
  }

  const STORED_VALUE_PATTERN = wholePartPattern(Object.keys(REPOSITORY_NAMES));

  // Display names that come from exactly one stored value, and that value.
  // A name two stored values share cannot be turned back, and is sent as typed.
  const STORED_VALUE_BY_NAME = (() => {
    const counts = new Map();

    for (const name of Object.values(REPOSITORY_NAMES)) {
      counts.set(name, (counts.get(name) || 0) + 1);
    }

    const storedValues = new Map();

    for (const [storedValue, name] of Object.entries(REPOSITORY_NAMES)) {
      if (counts.get(name) === 1) {
        storedValues.set(name, storedValue);
      }
    }

    return storedValues;
  })();

  const DISPLAY_NAME_PATTERN = wholePartPattern(STORED_VALUE_BY_NAME.keys());

  function repositoryName(sourceProject) {
    const value = String(sourceProject);
    return Object.prototype.hasOwnProperty.call(REPOSITORY_NAMES, value)
      ? REPOSITORY_NAMES[value]
      : value;
  }

  function displayIdentifier(identifier) {
    return String(identifier).replace(
      STORED_VALUE_PATTERN,
      (match, boundary, storedValue) => boundary + REPOSITORY_NAMES[storedValue],
    );
  }

  function storedIdentifier(text) {
    return String(text).replace(
      DISPLAY_NAME_PATTERN,
      (match, boundary, name) => boundary + STORED_VALUE_BY_NAME.get(name),
    );
  }

  // Rerank details: every string value in display form, except the matched
  // keywords, which are the words of the question as the user typed them.
  function displayRerankValue(value, key) {
    if (key === "matched_keywords") {
      return value;
    }

    if (typeof value === "string") {
      return displayIdentifier(value);
    }

    if (Array.isArray(value)) {
      return value.map((item) => displayRerankValue(item, null));
    }

    if (value && typeof value === "object") {
      const shown = {};

      for (const [entryKey, entryValue] of Object.entries(value)) {
        shown[entryKey] = displayRerankValue(entryValue, entryKey);
      }

      return shown;
    }

    return value;
  }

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
    // The question cannot change while its request runs, so the answer shown
    // always belongs to the question in the box.
    queryInput.readOnly = state.busy;
    askButton.disabled = state.busy;
    exampleSelect.disabled = state.busy;
    runButton.disabled = state.busy;
    clearButton.disabled = state.busy;
    answerButton.disabled = state.busy || !state.lastSuccessfulRetrieval;
    providerSelect.disabled = state.busy;
    for (const input of settingInputs) {
      input.disabled = state.busy;
    }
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
    state.evidenceFromAnswer = false;
    evidenceList.replaceChildren();
    evidenceState.textContent =
      "Ask a question to inspect its evidence, scores, and source lineage.";
    setEvidenceCount(0);
  }

  function clearAnswer() {
    state.answerEvidence = [];
    answerContent.replaceChildren(
      document.createTextNode("No grounded answer has been requested."),
    );
    answerMetadata.replaceChildren();
    answerState.textContent =
      "Ask a question to see a grounded answer here.";
    setAnswerStatus("neutral", "Awaiting evidence");
    renderNoRecordWords(null);
  }

  function buildFilters() {
    const filters = {};

    for (const filterName of filterNames) {
      const input = document.getElementById(filterName);
      const value = input.value.trim();

      if (value) {
        filters[filterName] =
          filterName === "schema_version" ? storedIdentifier(value) : value;
      }
    }

    return filters;
  }

  function buildRetrievalPayload() {
    const query = queryInput.value.trim();

    if (!query) {
      throw new Error("Question is required.");
    }

    const topK = Number(topKInput.value);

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

  function displayFilters(filters) {
    const shown = {};

    for (const [filterName, value] of Object.entries(filters || {})) {
      shown[filterName] =
        filterName === "source_project"
          ? repositoryName(value)
          : displayIdentifier(value);
    }

    return shown;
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
        filters: displayFilters(payload.filters),
        llm_provider: payload.llm_provider ?? null,
      },
      response: {
        status: payload.response.status ?? null,
        total_results: payload.response.total_results ?? null,
        answer_status: payload.response.answer_status ?? null,
        evidence_count: payload.response.evidence_count ?? null,
        reason: payload.response.answer_metadata?.reason ?? null,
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

  // A request that failed replaces the summary of the one before it.
  function renderFailedRequestSummary(requestPayload, error, stage) {
    const { request } = summarizeResponse({ ...requestPayload, response: {} }, stage);

    requestSummary.textContent = JSON.stringify(
      {
        stage,
        request,
        error: {
          http_status: error.httpStatus ?? null,
          code: error.detail?.code ?? null,
          message: error.message,
          request_id: error.detail?.request_id ?? null,
          trace_id: error.detail?.trace_id ?? null,
        },
      },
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

  // extraClass is optional; the wide class makes the item span the whole row.
  function appendLineageItem(container, label, value, extraClass) {
    const item = createElement(
      "div",
      extraClass ? `lineage-item ${extraClass}` : "lineage-item",
    );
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

  function formatScore(score) {
    return Number.isFinite(score) ? score.toFixed(4) : "—";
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
      createElement("span", "score-chip", `Score ${formatScore(record.score)}`),
      createElement("span", "score-chip", `Rerank ${formatScore(record.rerank_score)}`),
    );

    const evidenceText = createElement(
      "p",
      "evidence-text",
      record.text || "—",
    );

    appendLineageItem(
      lineage,
      "Source repository",
      repositoryName(evidenceValue(record, "source_project")),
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
      displayIdentifier(evidenceValue(record, "source_record_id")),
    );
    appendLineageItem(
      lineage,
      "Event timestamp",
      evidenceValue(record, "event_timestamp"),
    );
    appendLineageItem(
      lineage,
      "Schema version",
      displayIdentifier(evidenceValue(record, "schema_version")),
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
      displayIdentifier(
        firstDefined(record.document_id, citationFor(record).document_id),
      ),
    );

    if (
      record.rerank_explanation &&
      typeof record.rerank_explanation === "object"
    ) {
      appendLineageItem(
        lineage,
        "Rerank details",
        JSON.stringify(displayRerankValue(record.rerank_explanation, null)),
        "lineage-item-wide",
      );
    }

    // A card shows the start of its record; the button opens the whole
    // record and its lineage, and closes them again.
    const toggle = createElement(
      "button",
      "secondary-button evidence-toggle",
      "Show full record",
    );
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", () => {
      const isOpen = card.classList.toggle("is-open");
      toggle.textContent = isOpen ? "Show less" : "Show full record";
      toggle.setAttribute("aria-expanded", String(isOpen));
    });

    card.append(header, cardMeta, evidenceText, toggle, lineage);
    return card;
  }

  // fromAnswer: the records are those the answer kept; when it kept none,
  // the answer panel gives the reason, so no search advice is shown here.
  function renderEvidence(payload, citations = [], fromAnswer = false) {
    const results = Array.isArray(payload.results) ? payload.results : [];

    evidenceList.replaceChildren();
    state.evidenceFromAnswer = fromAnswer;
    setEvidenceCount(results.length);

    if (payload.status === "empty" || results.length === 0) {
      evidenceState.textContent = fromAnswer
        ? "No record was kept for this question. The answer panel says why."
        : "No evidence cards were returned. Adjust the query, mode, score threshold, or metadata filters.";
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

    if (!card.classList.contains("is-open")) {
      card.querySelector(".evidence-toggle")?.click();
    }

    for (const marked of evidenceList.querySelectorAll(".evidence-highlight")) {
      marked.classList.remove("evidence-highlight");
    }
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

    // A question refused before the provider names none, and used no prompt.
    const refusedBeforeProvider =
      payload.answer_status === "insufficient_evidence" && !payload.provider_name;

    appendDetailItem(
      answerMetadata,
      "Provider",
      refusedBeforeProvider
        ? "not called"
        : firstDefined(payload.provider_name, providerSelect.value),
    );
    // The engine that wrote the answer, not a model of the indexed records.
    // The record-quoting answer uses no prompt.
    appendDetailItem(
      answerMetadata,
      "Answer engine",
      firstDefined(payload.model_name, "—"),
    );
    appendDetailItem(
      answerMetadata,
      "Engine version",
      firstDefined(payload.model_version, "—"),
    );
    appendDetailItem(
      answerMetadata,
      "Prompt version",
      payload.provider_name === "extractive"
        ? "not used"
        : refusedBeforeProvider
          ? "not used"
          : firstDefined(payload.prompt_version, "—"),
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

  // The refusal hint, by the reason of the refusal. A word or an id that is a
  // stored source value, or holds one, is left out, so the hint never shows
  // one. Any other answer hides the hint.
  // - below_relevance_floor: the question words that are in no record; when
  //   the answer says off_topic (no word of the question is in any record),
  //   the hint says so first. "Off topic" is about the indexed records only.
  // - named_entity_not_found: the ids that no kept record holds. An id with a
  //   kind, "user 42 (prediction)", is held by records of another kind only.
  // - no_summary_record: a totals question that no summary record answers.
  // - instruction_in_question: the question holds an order to the service.
  // - not_answerable_from_records: the records found are about the question
  //   but cannot answer it; answer_metadata.not_answerable says why.
  // - the reasons of REASON_HINTS: one fixed sentence each.
  // provider_declined has no hint: the state sentence of the answer says it.
  const REASON_HINTS = Object.freeze({
    below_min_score:
      "The records that fit the question score below the minimum score of the search settings.",
    evidence_exceeds_prompt_limit:
      "The first record found is too large for the prompt, so no answer was written.",
    empty_retrieval: "The search returned no record for this question and these settings.",
  });
  const NOT_ANSWERABLE_HINTS = Object.freeze({
    who: "No record found names who did this, so it was not answered.",
    negated_status:
      "Every record found has the status the question rules out; the index holds none without it.",
    comparison:
      "This compares records with each other, which an answer quoting records cannot settle. Ask about one of them.",
  });
  const KIND_LABEL_PATTERN = /^(.+) \((prediction|features|drift)\)$/;
  const KIND_NAMES = Object.freeze({
    prediction: "prediction",
    features: "user feature record",
    drift: "drift check",
  });
  const NEXT_STEP_HINT =
    "Name a record (a user id, a model version, a campaign id) or use the words the records use.";
  // For a question that did name something: every missing word holds a digit.
  const MISSING_NUMBER_HINT =
    "The index holds only a part of some sources; Source reads in the index summary says how much was read.";

  function renderNoRecordWords(metadata) {
    const reason =
      metadata && typeof metadata === "object" ? metadata.reason : undefined;

    if (reason === "instruction_in_question") {
      answerHint.textContent =
        "The question holds an instruction to the service, so it was not answered. Ask only what to look up.";
      answerHint.hidden = false;
      return;
    }

    if (reason === "not_answerable_from_records") {
      const kind = typeof metadata.not_answerable === "string" ? metadata.not_answerable : "";
      const thing = kind.startsWith("which_") ? kind.slice("which_".length) : "";
      answerHint.textContent =
        (Object.hasOwn(NOT_ANSWERABLE_HINTS, kind) && NOT_ANSWERABLE_HINTS[kind]) ||
        (/^(product|campaign|customer|user)$/.test(thing)
          ? `No record found names a ${thing}; the records that matched only count or describe them.`
          : "The records found are about the question but cannot answer it.");
      answerHint.hidden = false;
      return;
    }

    if (typeof reason === "string" && Object.hasOwn(REASON_HINTS, reason)) {
      answerHint.textContent = REASON_HINTS[reason];
      answerHint.hidden = false;
      return;
    }

    const namedIds =
      metadata &&
      typeof metadata === "object" &&
      metadata.reason === "named_entity_not_found" &&
      Array.isArray(metadata.named_ids_not_found)
        ? metadata.named_ids_not_found.filter(
            (id) => typeof id === "string" && id && displayIdentifier(id) === id,
          )
        : [];
    const withKind = namedIds
      .map((id) => KIND_LABEL_PATTERN.exec(id))
      .filter(Boolean)
      .map((match) => `no ${KIND_NAMES[match[2]]} for ${match[1]}`);
    if (withKind.length) {
      answerHint.textContent = `The index holds ${withKind.join(", ")}. Other records name it, but they do not answer this.`;
      answerHint.hidden = false;
      return;
    }
    if (namedIds.length) {
      answerHint.textContent = `No record found for ${namedIds.join(", ")}. The records that matched the other words are about something else.`;
      answerHint.hidden = false;
      return;
    }

    const noSummary = reason === "no_summary_record";
    const words =
      metadata &&
      typeof metadata === "object" &&
      (metadata.reason === "below_relevance_floor" || noSummary) &&
      Array.isArray(metadata.words_in_no_record)
        ? metadata.words_in_no_record.filter(
            (word) =>
              typeof word === "string" && word && displayIdentifier(word) === word,
          )
        : [];

    if (noSummary) {
      const noRecord = words.length
        ? ` These words appear in no record: ${words.join(", ")}.`
        : "";
      answerHint.textContent = `This asks for a count, a total or a ranking, and no summary record holds it.${noRecord} Totals are answered only from the summary records of a source.`;
      answerHint.hidden = false;
      return;
    }

    if (!words.length) {
      answerHint.textContent = "";
      answerHint.hidden = true;
      return;
    }

    answerHint.textContent =
      metadata.off_topic === true
        ? `Off topic for the indexed records. None of these words appear in any record: ${words.join(", ")}`
        : `These words appear in no record: ${words.join(", ")}. ${
            words.every((word) => /\d/.test(word)) ? MISSING_NUMBER_HINT : NEXT_STEP_HINT
          }`;
    answerHint.hidden = false;
  }

  function renderAnswer(payload) {
    const answerStatus = payload.answer_status || "error";
    const reason = payload.answer_metadata?.reason;

    renderNoRecordWords(payload.answer_metadata);

    if (answerStatus === "ok") {
      setAnswerStatus("success", "Grounded answer");
      answerState.textContent =
        "Answer generated from the returned evidence. Select a citation to focus its evidence card.";
    } else if (answerStatus === "insufficient_evidence") {
      setAnswerStatus("warning", "Insufficient evidence");
      if (reason === "provider_declined") {
        answerState.textContent =
          "The provider found no answer to this question in the records below, so the service did not claim a result.";
      } else {
        answerState.textContent =
          "None of the candidate records may be used for this question, so the service did not claim a result.";
        if (!answerHint.hidden) {
          answerState.textContent += " The note below says why.";
        }
      }
    } else {
      setAnswerStatus("error", "Answer error");
      answerState.textContent =
        reason === "grounding_rejected"
          ? "The answer was withheld: it could not be verified against the records it cites. The request summary holds the reason code."
          : "The answer service returned an error state. Inspect the request summary.";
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

  function formatCount(value) {
    return Number.isInteger(value) ? value.toLocaleString("en-US") : "not known";
  }

  function sourceReadText(read) {
    let limit = "not known";

    if (read.slice_limit === null) {
      limit = "no limit";
    } else if (Number.isInteger(read.slice_limit)) {
      limit = formatCount(read.slice_limit);
    }

    let truncated = "not known";

    if (read.truncated === true) {
      truncated = "yes";
    } else if (read.truncated === false) {
      truncated = "no";
    }

    const parts = [
      `Records read ${formatCount(read.records_read)}`,
      `Limit ${limit}`,
      `Truncated ${truncated}`,
    ];

    // The read of a source taken from one batch run: the predictions.
    if ("batch_run_id" in read || "selection_row_count" in read) {
      let batchRun = "not known";

      if (read.batch_run_id === null) {
        batchRun = "none";
      } else if (typeof read.batch_run_id === "string" && read.batch_run_id) {
        batchRun = read.batch_run_id;
      }

      parts.push(
        `Batch run ${batchRun}`,
        `Selection rows ${formatCount(read.selection_row_count)}`,
      );
    }

    return parts.join(" · ");
  }

  function renderSourceReads(sourceReads, status) {
    const section = createElement("div", "source-reads-list");
    section.append(createElement("h3", null, "Source reads"));

    const entries =
      sourceReads && typeof sourceReads === "object" && !Array.isArray(sourceReads)
        ? Object.entries(sourceReads)
            .filter(([, read]) => read && typeof read === "object")
            .sort(([first], [second]) => (first < second ? -1 : first > second ? 1 : 0))
        : [];

    if (!entries.length) {
      section.append(
        createElement(
          "p",
          null,
          status === "ok"
            ? "Source reads are not known: this index was built before reads were recorded."
            : "Source reads are not known.",
        ),
      );
      return section;
    }

    for (const [sourceId, read] of entries) {
      const item = createElement("p", null);
      item.append(
        createElement("strong", null, `${displayIdentifier(sourceId)}: `),
        document.createTextNode(sourceReadText(read)),
      );
      section.append(item);
    }

    return section;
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
    indexSummary.append(renderSourceReads(payload.source_reads, payload.status));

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
          createElement("strong", null, `${displayIdentifier(source)}: `),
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

    // The service's own errors: an object with a code, a message and the ids
    // of the request, which are also in the log.
    if (payload && typeof payload.detail?.message === "string") {
      const requestId = payload.detail.request_id;
      const suffix =
        typeof requestId === "string" && requestId ? ` Request id: ${requestId}` : "";
      return `Request failed (${statusCode}): ${payload.detail.message}${suffix}`;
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
      const error = new Error(apiErrorMessage(responsePayload, response.status));
      error.httpStatus = response.status;
      error.detail = responsePayload?.detail;
      throw error;
    }

    return responsePayload ?? {};
  }

  function showValidationError(error) {
    state.lastSuccessfulRetrieval = null;
    state.answerEvidence = [];
    clearAnswer();
    clearEvidence();
    setStatus("error", "Validation error");
    setMessage("error", error.message);
    updateControls();
  }

  async function runRetrieval() {
    let requestPayload;

    try {
      requestPayload = buildRetrievalPayload();
    } catch (error) {
      showValidationError(error);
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
      state.shownQuery = queryInput.value.trim();

      if (
        responsePayload.status === "ok" &&
        Array.isArray(responsePayload.results) &&
        responsePayload.results.length > 0
      ) {
        state.lastSuccessfulRetrieval = requestPayload;
        setStatus("success", "Evidence ready");
        setAnswerStatus("neutral", "Evidence ready");
        answerState.textContent =
          "Candidate evidence is ready. Request a grounded answer from it here.";
        setMessage(
          "success",
          `Retrieved ${responsePayload.results.length} candidate record(s). The answer step keeps only those that hold enough of the question.`,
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
      renderFailedRequestSummary(requestPayload, error, "retrieve");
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

    // An earlier answer, and the cards that came with it, do not stay beside
    // the new request or its failure. Cards of a search alone stay.
    if (state.evidenceFromAnswer) {
      clearEvidence();
    }
    clearAnswer();
    setBusy(true);
    setStatus("neutral", "Answering");
    setMessage("", "Searching the records and writing the answer…");
    setAnswerStatus("neutral", "Generating");
    answerState.textContent =
      "Searching the records with these controls, then answering from the records kept.";

    try {
      const responsePayload = await fetchJson(ANSWER_ENDPOINT, requestPayload);

      state.answerEvidence = Array.isArray(responsePayload.results)
        ? responsePayload.results
        : [];

      renderEvidence(responsePayload, responsePayload.citations, true);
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
      renderFailedRequestSummary(requestPayload, error, "answer");
      setStatus("error", "Answer error");
      setAnswerStatus("error", "Answer error");
      answerState.textContent =
        "The answer request failed. Ask again, or use Show evidence only.";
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

  // Ask: one request to the answer endpoint, which searches the records and
  // returns the answer with the records it kept. Show evidence only searches
  // without an answer.
  async function askQuestion() {
    if (state.busy) {
      return;
    }

    let requestPayload;

    try {
      requestPayload = buildRetrievalPayload();
    } catch (error) {
      showValidationError(error);
      return;
    }

    clearEvidence();
    clearAnswer();
    state.lastSuccessfulRetrieval = requestPayload;
    state.shownQuery = queryInput.value.trim();
    await generateAnswer();
  }

  askButton.addEventListener("click", () => {
    void askQuestion();
  });

  // Enter asks; Shift+Enter starts a new line in the question.
  queryInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      void askQuestion();
    }
  });

  // An example question is put in the question box; nothing is asked until
  // the person asks.
  queryInput.addEventListener("input", () => {
    if (exampleSelect.value && exampleSelect.value !== queryInput.value) {
      exampleSelect.value = "";
    }
  });

  exampleSelect.addEventListener("change", () => {
    if (!exampleSelect.value) {
      return;
    }
    queryInput.value = exampleSelect.value;
    queryInput.dispatchEvent(new Event("input", { bubbles: true }));
    queryInput.focus();
  });

  function discardShownResults(message) {
    state.shownQuery = null;
    state.lastSuccessfulRetrieval = null;
    clearEvidence();
    clearAnswer();
    setStatus("neutral", "Ready");
    setMessage("", message);
    updateControls();
  }

  // A question that was changed after its results were shown no longer belongs
  // to them: the evidence, the answer and the hint are cleared.
  queryInput.addEventListener("input", () => {
    if (state.busy || state.shownQuery === null) {
      return;
    }
    if (queryInput.value.trim() === state.shownQuery) {
      return;
    }
    discardShownResults("The question changed. Ask again for the new question.");
  });

  // The same for a search setting. Generate sends the settings of the search
  // it follows, so it is locked until the changed settings were searched.
  for (const input of settingInputs) {
    input.addEventListener("input", () => {
      if (state.busy || state.shownQuery === null) {
        return;
      }
      discardShownResults("The search settings changed. Ask again with the new settings.");
    });
  }

  clearButton.addEventListener("click", () => {
    form.reset();
    // The provider menu is outside the form.
    providerSelect.value = "extractive";
    state.shownQuery = null;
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
