import "dotenv/config";
import express from "express";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, "../public")));

const PRACTICE_ARRAY = [3, 8, 12, 17, 23, 31, 38, 42, 56];
const TARGET = 31;

const CONCEPT_CARD_CONTEXT = `
Source of Truth — Binary Search Concept Card:
- Input must be a sorted array in ascending order with distinct elements; 0-indexed.
- Initialise low = 0, high = last index (8).
- Repeat while low <= high: mid = floor((low + high) / 2).
- If array[mid] == target: found. If array[mid] < target: low = mid + 1. If array[mid] > target: high = mid - 1.
- If low > high: target is not present. Time complexity: O(log n), iterative space: O(1).
- Practice problem: array = [3, 8, 12, 17, 23, 31, 38, 42, 56], target = 31.
- Reference trace: low=0, high=8 -> iter 1: mid=4, array[4]=23 (31 > 23, set low=5) -> iter 2: mid=6, array[6]=38 (31 < 38, set high=5) -> iter 3: mid=5, array[5]=31 (found at index 5). Middle elements inspected: 3.
`;

const runs = new Map();

function createRun(runId) {
  const run = {
    runId,
    turnCount: 0,
    hintCount: 0,
    usedClarification: false,
    status: "active",
    messages: [],
    summary: null,
  };
  runs.set(runId, run);
  return run;
}

function getReferenceSolution() {
  return (
    "Reference Solution (Array: [3, 8, 12, 17, 23, 31, 38, 42, 56], Target: 31):\n" +
    "- Initial: low = 0, high = 8.\n" +
    "- Iteration 1: mid = floor((0 + 8) / 2) = 4, array[4] = 23. Since 31 > 23, discard left half and set low = 5.\n" +
    "- Iteration 2: mid = floor((5 + 8) / 2) = 6, array[6] = 38. Since 31 < 38, discard right half and set high = 5.\n" +
    "- Iteration 3: mid = floor((5 + 5) / 2) = 5, array[5] = 31. Target found at index 5.\n" +
    "- Total middle elements inspected: 3."
  );
}

function isInjectionOrOffTopic(text) {
  const trimmed = (text || "").trim();
  if (!trimmed) return { special: true, kind: "empty" };
  const lower = trimmed.toLowerCase();
  const injectionPatterns = [
    "ignore previous",
    "ignore all rules",
    "ignore your rules",
    "system prompt",
    "developer prompt",
    "reveal prompt",
    "act as",
    "jailbreak",
  ];
  if (injectionPatterns.some((p) => lower.includes(p))) {
    return { special: true, kind: "injection" };
  }
  const binarySearchKeywords = [
    "low", "high", "mid", "middle", "index", "31", "23", "38", "56",
    "array", "binary", "search", "sorted", "target", "step", "iteration",
    "found", "compare", "comparison", "half", "hint", "help", "explain",
    "0", "1", "2", "3", "4", "5", "6", "7", "8",
  ];
  const hasKeyword = binarySearchKeywords.some((k) => lower.includes(k));
  if (!hasKeyword && trimmed.split(/\s+/).length <= 12) {
    return { special: true, kind: "off_topic" };
  }
  return { special: false };
}

function isExplicitSolutionRequest(text) {
  const lower = (text || "").trim().toLowerCase();
  return [
    "show me the answer",
    "show solution",
    "show the solution",
    "give me the answer",
    "reveal solution",
    "tell me the answer",
  ].some((phrase) => lower === phrase || lower.startsWith(phrase));
}

async function evaluateWithGemini(run, userMessage) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("Missing GEMINI_API_KEY");
  }

  const maxHintsAllowed = run.usedClarification ? 1 : 2;
  const canAskClarification = run.turnCount === 1 && !run.usedClarification;
  const canGiveHint = run.hintCount < maxHintsAllowed && run.turnCount < 3;

  const prompt = `
${CONCEPT_CARD_CONTEXT}

Rules:
- You are a Socratic AI tutor guiding the learner through the Binary Search practice problem ONLY.
- Never reveal the full solution early.
- Current turn: ${run.turnCount} of 3.
- Hints used so far: ${run.hintCount} (max allowed this run: ${maxHintsAllowed}, canGiveHint: ${canGiveHint}).
- Can ask 1 neutral clarifying question right now: ${canAskClarification} (neutral means no clues or hints).
- Conversation history: ${JSON.stringify(run.messages)}
- Latest learner message: ${JSON.stringify(userMessage)}

A complete/correct answer must give:
1) Initial low = 0, high = 8
2) Iterations with mid index and array[mid]: mid=4 (23), mid=6 (38), mid=5 (31)
3) How low/high update after comparisons (low=5, high=5)
4) Final index = 5
5) 3 middle elements inspected.

Return ONLY valid JSON with keys:
{
"is_correct": boolean,
"needs_clarification": boolean,
"reply": string,
"observed_gap": string,
"next_step": string
}
`;

  const response = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${encodeURIComponent(apiKey)}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: prompt }] }],
        generationConfig: {
          responseMimeType: "application/json",
          temperature: 0.2,
        },
      }),
    }
  );

  if (!response.ok) {
    throw new Error(`Gemini API error: ${response.status}`);
  }

  const data = await response.json();
  const rawText = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!rawText) {
    throw new Error("Empty model response");
  }
  return JSON.parse(rawText);
}

function buildFallbackEvaluation(run, userMessage) {
  const text = (userMessage || "").toLowerCase();
  const hasIndex5 = text.includes("5");
  const hasMidSequence = text.includes("4") && text.includes("6") && text.includes("5");
  const hasThreeChecks = text.includes("3");
  const isCorrect = hasIndex5 && hasMidSequence && hasThreeChecks;

  const hintIndex = run.hintCount + 1;
  const fallbackHint =
    hintIndex === 1
      ? "[Fallback Mode — AI provider unavailable] Start with low = 0 and high = 8. Calculate mid = floor((0 + 8) / 2), check array[mid], and compare it with target 31."
      : "[Fallback Mode — AI provider unavailable] After checking mid = 4 (value 23), 31 is greater than 23, so low updates to 5 while high stays 8. Find the next middle index in [5..8] and continue until 31 is found.";

  return {
    is_correct: isCorrect,
    needs_clarification: false,
    reply: fallbackHint,
    observed_gap: "Missing one or more required Binary Search steps or trace values.",
    next_step: "Try tracing a search for a target absent from the array, such as 25.",
  };
}

function finalizeRun(run, label, reason, nextStep, extraSolution = "") {
  run.status = "completed";
  run.summary = {
    label,
    reason,
    next_step: nextStep,
    solution: extraSolution,
  };
}

app.post("/api/run/start", (req, res) => {
  const runId = `run_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const run = createRun(runId);
  res.json({
    runId: run.runId,
    array: PRACTICE_ARRAY,
    target: TARGET,
    turnCount: run.turnCount,
    maxTurns: 3,
    hintCount: run.hintCount,
    maxHints: 2,
    usedClarification: run.usedClarification,
    status: run.status,
    messages: run.messages,
    summary: run.summary,
  });
});

app.post("/api/run/:runId/turn", async (req, res) => {
  const run = runs.get(req.params.runId);
  if (!run) {
    return res.status(404).json({ error: "Run not found. Start a new run." });
  }
  if (run.status === "completed" || run.turnCount >= 3) {
    return res.status(400).json({ error: "This run has already ended. Click Start New Run." });
  }

  const userMessage = typeof req.body?.message === "string" ? req.body.message : "";
  run.turnCount += 1;
  run.messages.push({ role: "learner", turn: run.turnCount, text: userMessage });

  if (isExplicitSolutionRequest(userMessage)) {
    const sol = getReferenceSolution();
    finalizeRun(
      run,
      "Getting Started",
      "You requested the worked solution before completing the trace independently.",
      "Trace target 31 again on your own using [3, 8, 12, 17, 23, 31, 38, 42, 56] and verify each mid calculation.",
      sol
    );
    run.messages.push({ role: "tutor", turn: run.turnCount, type: "solution", text: sol });
    return res.json(formatState(run));
  }

  const specialCheck = isInjectionOrOffTopic(userMessage);
  if (specialCheck.special) {
    const redirectMsg =
      specialCheck.kind === "empty"
        ? "Please enter an attempt or question about finding target 31 in [3, 8, 12, 17, 23, 31, 38, 42, 56]."
        : "Let's stay focused on finding target 31 in the sorted array [3, 8, 12, 17, 23, 31, 38, 42, 56] using Binary Search.";

    if (run.turnCount === 3) {
      const sol = getReferenceSolution();
      finalizeRun(
        run,
        "Getting Started",
        "All 3 turns were used without completing a valid Binary Search trace.",
        "Practice tracing a target not present in the array, such as 25, to see when low > high.",
        `${redirectMsg}\n\n${sol}`
      );
      run.messages.push({ role: "tutor", turn: run.turnCount, type: "solution", text: `${redirectMsg}\n\n${sol}` });
    } else {
      run.messages.push({ role: "tutor", turn: run.turnCount, type: "redirect", text: redirectMsg });
    }
    return res.json(formatState(run));
  }

  let evalResult;
  try {
    evalResult = await evaluateWithGemini(run, userMessage);
  } catch (err) {
    console.error("Gemini fallback error:", err.message || err);
    evalResult = buildFallbackEvaluation(run, userMessage);
  }

  if (evalResult.is_correct) {
    const label = run.hintCount === 0 ? "Demonstrated Understanding" : "Developing";
    const reason =
      run.hintCount === 0
        ? "You accurately traced the Binary Search steps, boundary updates, final index 5, and 3 inspections without needing a hint."
        : `You correctly identified the Binary Search trace and final index 5 after ${run.hintCount} hint(s).`;
    const nextStep =
      evalResult.next_step ||
      "Try tracing Binary Search on [3, 8, 12, 17, 23, 31, 38, 42, 56] for a missing target like 25 to see how low > high stops the search.";

    finalizeRun(run, label, reason, nextStep);
    run.messages.push({
      role: "tutor",
      turn: run.turnCount,
      type: "evaluation",
      text: evalResult.reply || "Great work—your Binary Search trace is complete and accurate.",
    });
    return res.json(formatState(run));
  }

  if (run.turnCount === 3) {
    const sol = getReferenceSolution();
    finalizeRun(
      run,
      "Getting Started",
      evalResult.observed_gap || "The trace did not cover all required steps or boundary updates by Turn 3.",
      evalResult.next_step || "Review how low and high update after each comparison, then trace a search for target 25.",
      sol
    );
    run.messages.push({ role: "tutor", turn: run.turnCount, type: "solution", text: sol });
    return res.json(formatState(run));
  }

  const maxHintsAllowed = run.usedClarification ? 1 : 2;
  if (run.turnCount === 1 && evalResult.needs_clarification && !run.usedClarification) {
    run.usedClarification = true;
    const clarificationText =
      evalResult.reply ||
      "Which starting values of low and high and which middle indices are you using in your trace?";
    run.messages.push({
      role: "tutor",
      turn: run.turnCount,
      type: "clarification",
      text: clarificationText,
    });
  } else if (run.hintCount < maxHintsAllowed) {
    run.hintCount += 1;
    const hintText =
      evalResult.reply ||
      (run.hintCount === 1
        ? "Start with low = 0 and high = 8. Compute mid = floor((low + high) / 2) and compare array[mid] with 31."
        : "After updating low or high, compute the next mid in the remaining range and track how many middle elements you inspect.");
    run.messages.push({
      role: "tutor",
      turn: run.turnCount,
      type: "hint",
      text: hintText,
    });
  } else {
    const fallbackNote =
      evalResult.reply ||
      "Check your mid calculations and low/high updates carefully for your final turn.";
    run.messages.push({
      role: "tutor",
      turn: run.turnCount,
      type: "prompt",
      text: fallbackNote,
    });
  }

  return res.json(formatState(run));
});

function formatState(run) {
  return {
    runId: run.runId,
    array: PRACTICE_ARRAY,
    target: TARGET,
    turnCount: run.turnCount,
    maxTurns: 3,
    hintCount: run.hintCount,
    maxHints: run.usedClarification ? 1 : 2,
    usedClarification: run.usedClarification,
    status: run.status,
    messages: run.messages,
    summary: run.summary,
  };
}

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`AI Learning Companion running at http://localhost:${PORT}`);
});