// OpenAI tools ⇄ ChatGPT Web text convention.
//
// The Web conversation endpoint (/backend-api/f/conversation) has no native
// function-calling channel: tools sent by the client never reach the model.
// But the model follows a caller-defined text convention reliably when the
// instruction is explicit and inline (verified live on pooled Free accounts:
// a tool preamble in the user message made gpt-6-luna answer with ONLY
// `<tool_call>{"name":"Bash","arguments":{…}}</tool_call>`, and it continued
// correctly once the result arrived as a `[tool_result …]` message).
//
// So we render the tool catalog into the text, parse `<tool_call>` blocks out
// of the streamed answer, and surface them as Responses `function_call` items
// (or Chat Completions `tool_calls`). Results come back as
// `function_call_output` input items, rendered into the next turn's text.
//
// Two Web renderer quirks are handled here:
// - The first model turn wraps tag-like text in `<escape>…</escape>`.
// - The model may decorate its answer with `<badge>` / `<icon>` widgets.

import crypto from "node:crypto";

export const INVALID_CALL_TOOL = "gptfree_invalid_tool_call";

const OPEN_TAG = "<tool_call>";
const CLOSE_TAG = "</tool_call>";

// ---------------------------------------------------------------------------
// Tool catalog normalization (Responses, Chat Completions, Anthropic shapes)

const rid = (prefix) => `${prefix}_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;

const CUSTOM_SCHEMA = {
  type: "object",
  properties: { input: { type: "string", description: "The complete raw text for this tool, verbatim." } },
  required: ["input"],
  additionalProperties: false,
};

const LOCAL_SHELL_SCHEMA = {
  type: "object",
  properties: {
    command: { type: "array", items: { type: "string" }, description: "The command and its arguments as an argv array." },
    workdir: { type: "string", description: "Working directory for the command." },
  },
  required: ["command"],
};

const OBJECT_SCHEMA = { type: "object", properties: {} };

// The gateway expands a `namespace` tool entry into one flat function per
// subtool, named `namespace__name` (first 55 characters plus "_" plus the
// first 8 hex of sha256(namespace NUL name) when longer than 64). The bridge
// does the same so the text catalog shows the name the client expects back.
function flatName(namespace, name) {
  const flat = `${namespace}__${name}`;
  if (flat.length <= 64) return flat;
  const sum = crypto.createHash("sha256").update(`${namespace}\u0000${name}`).digest("hex");
  return `${flat.slice(0, 55)}_${sum.slice(0, 8)}`;
}

const unsealed = (schema) => {
  const strip = (v) => {
    if (Array.isArray(v)) return v.map(strip);
    if (v && typeof v === "object") {
      const out = {};
      for (const [k, x] of Object.entries(v)) if (!(k === "encrypted" && typeof x === "boolean")) out[k] = strip(x);
      return out;
    }
    return v;
  };
  return schema && typeof schema === "object" ? strip(schema) : schema;
};

const customDescription = (t) => {
  let d = String(t?.description ?? "").trim();
  if (d) d += "\n\n";
  d += "Put the tool's whole free-form input, as it is to be run, in the `input` string; it is passed on as written, so it is not itself JSON.";
  if (t?.format?.type === "grammar" && String(t.format.definition ?? "").trim()) {
    d += `\n\nThe input follows this ${t.format.syntax || "the"} grammar:\n${String(t.format.definition).trim()}`;
  }
  return d;
};

const paramsOf = (p) => (p && typeof p === "object" ? p : OBJECT_SCHEMA);

function pushSpec(out, seen, spec) {
  if (seen.has(spec.name)) return;
  seen.add(spec.name);
  out.push(spec);
}

/**
 * Client tool declarations → flat spec list.
 * Each spec: { name, clientName, namespace?, kind, description, parameters }.
 * Built-in provider tools (web_search, code_interpreter, …) are skipped: the
 * Web model cannot run them and a text convention cannot either.
 */
export function normalizeToolSpecs(tools) {
  const out = [];
  const seen = new Set();
  if (!Array.isArray(tools)) return out;
  for (const t of tools) {
    if (!t || typeof t !== "object") continue;
    const type = String(t.type || "").toLowerCase();
    if (type === "namespace" && typeof t.name === "string" && Array.isArray(t.tools)) {
      for (const nt of t.tools) {
        if (!nt || typeof nt !== "object" || typeof nt.name !== "string" || !nt.name) continue;
        const ntType = String(nt.type || "function").toLowerCase();
        const flat = flatName(t.name, nt.name);
        if (ntType === "custom") {
          pushSpec(out, seen, { name: flat, clientName: nt.name, namespace: t.name, kind: "custom", description: customDescription(nt), parameters: CUSTOM_SCHEMA });
        } else if (ntType === "function" || !nt.type) {
          pushSpec(out, seen, { name: flat, clientName: nt.name, namespace: t.name, kind: "function", description: String(nt.description ?? ""), parameters: paramsOf(unsealed(nt.parameters)) });
        }
      }
      continue;
    }
    if (type === "local_shell") {
      pushSpec(out, seen, { name: "local_shell", clientName: "local_shell", kind: "local_shell", description: "Run a shell command on the local machine and return its output.", parameters: LOCAL_SHELL_SCHEMA });
      continue;
    }
    if (type === "custom" && typeof t.name === "string" && t.name) {
      pushSpec(out, seen, { name: t.name, clientName: t.name, kind: "custom", description: customDescription(t), parameters: CUSTOM_SCHEMA });
      continue;
    }
    if (type && type !== "function") continue; // web_search, file_search, computer_use_preview, …
    // Responses flat form: { type:"function", name, description, parameters }
    if (typeof t.name === "string" && t.name) {
      pushSpec(out, seen, { name: t.name, clientName: t.name, kind: "function", description: String(t.description ?? ""), parameters: paramsOf(t.parameters) });
      continue;
    }
    // Chat Completions / Anthropic form: { type:"function", function:{ name, description, parameters|input_schema } }
    const fn = t.function;
    if (fn && typeof fn === "object" && typeof fn.name === "string" && fn.name) {
      pushSpec(out, seen, {
        name: fn.name,
        clientName: fn.name,
        kind: "function",
        description: String(fn.description ?? ""),
        parameters: paramsOf(fn.parameters ?? fn.input_schema),
      });
    }
  }
  return out;
}

/**
 * tool_choice in any client spelling → { mode: 'auto'|'required'|'forced'|'none', name?, allowed? }.
 * allowed (Set of names) restricts the catalog to those tools.
 */
export function normalizeToolChoice(choice) {
  if (choice === undefined || choice === null || choice === "auto") return { mode: "auto" };
  if (choice === "none") return { mode: "none" };
  if (choice === "required") return { mode: "required" };
  if (typeof choice === "string") return { mode: "auto" };
  if (typeof choice !== "object") return { mode: "auto" };
  const type = String(choice.type || "").toLowerCase();
  if (type === "none") return { mode: "none" };
  if (type === "any") return { mode: "required" };
  if (type === "tool" && typeof choice.name === "string" && choice.name) return { mode: "forced", name: choice.name };
  if (type === "function") {
    const name = choice.name ?? choice.function?.name;
    if (typeof name === "string" && name) return { mode: "forced", name };
  }
  if (type === "allowed_tools" && Array.isArray(choice.tools)) {
    const allowed = new Set();
    for (const t of choice.tools) {
      if (!t || typeof t !== "object") continue;
      if (t.type === "function" && typeof t.function?.name === "string") allowed.add(t.function.name);
      else if (typeof t.name === "string") allowed.add(t.name);
      else if (t.type === "custom" && typeof t.name === "string") allowed.add(t.name);
    }
    const mode = choice.mode === "required" ? "required" : "auto";
    return allowed.size ? { mode, allowed } : { mode };
  }
  return { mode: "auto" };
}

// ---------------------------------------------------------------------------
// Schema slimming + preamble

const SCHEMA_ANNOTATIONS = new Set([
  "description", "title", "examples", "example", "default", "$comment",
  "deprecated", "readOnly", "writeOnly", "markdownDescription",
]);
const SCHEMA_NESTED = new Set(["properties", "patternProperties", "$defs", "definitions"]);
const SCHEMA_SINGLE = new Set(["items", "additionalProperties", "contains", "propertyNames", "if", "then", "else", "not"]);
const SCHEMA_ARRAY = new Set(["anyOf", "oneOf", "allOf", "prefixItems"]);

/** Strip annotation keywords recursively; keeps types/required/enum/structure. */
export function slimSchema(schema, depth = 0) {
  if (!schema || typeof schema !== "object" || Array.isArray(schema) || depth > 8) return schema;
  const out = {};
  for (const [k, v] of Object.entries(schema)) {
    if (SCHEMA_ANNOTATIONS.has(k)) continue;
    if (SCHEMA_NESTED.has(k) && v && typeof v === "object") {
      out[k] = Object.fromEntries(Object.entries(v).map(([pk, pv]) => [pk, slimSchema(pv, depth + 1)]));
    } else if (SCHEMA_SINGLE.has(k) && v && typeof v === "object") {
      out[k] = slimSchema(v, depth + 1);
    } else if (SCHEMA_ARRAY.has(k) && Array.isArray(v)) {
      out[k] = v.map((x) => slimSchema(x, depth + 1));
    } else {
      out[k] = v;
    }
  }
  return out;
}

const SCHEMA_CAP = 3072;

function boundedParameters(spec) {
  const slim = slimSchema(spec.parameters);
  const json = JSON.stringify(slim);
  if (json.length <= SCHEMA_CAP) return slim;
  const required = Array.isArray(spec.parameters?.required) ? spec.parameters.required : [];
  return { type: "object", properties: {}, ...(required.length ? { required } : {}) };
}

function formatType(schema, depth = 0) {
  if (!schema || typeof schema !== "object") return "any";
  if (Array.isArray(schema.enum) && schema.enum.length) {
    const vals = schema.enum.slice(0, 6).map((v) => JSON.stringify(v));
    if (schema.enum.length > 6) vals.push("…");
    return vals.join("|");
  }
  const union = schema.anyOf || schema.oneOf;
  if (Array.isArray(union) && union.length && depth < 2) {
    return union.slice(0, 4).map((x) => formatType(x, depth + 1)).join("|");
  }
  const t = Array.isArray(schema.type) ? schema.type.join("|") : schema.type;
  if (t === "array" || schema.items) {
    return `${depth < 2 && schema.items ? formatType(schema.items, depth + 1) : "any"}[]`;
  }
  if ((t === "object" || schema.properties) && schema.properties && typeof schema.properties === "object" && depth < 2) {
    const req = new Set(Array.isArray(schema.required) ? schema.required : []);
    const entries = Object.entries(schema.properties);
    const parts = entries.slice(0, 10).map(([k, v]) => `${k}${req.has(k) ? "!" : "?"}:${formatType(v, depth + 1)}`);
    if (entries.length > 10) parts.push("…");
    return `{${parts.join(",")}}`;
  }
  return t || "any";
}

export function compactToolLine(spec) {
  const props = spec.parameters?.properties && typeof spec.parameters.properties === "object" ? spec.parameters.properties : {};
  const req = new Set(Array.isArray(spec.parameters?.required) ? spec.parameters.required : []);
  const params = Object.entries(props).map(([k, v]) => `${k}${req.has(k) ? "!" : "?"}: ${formatType(v, 0)}`).join(", ");
  const desc = String(spec.description || "").replace(/\s+/g, " ").trim().slice(0, 160) || "(no description)";
  return `- ${spec.name}(${params}): ${desc}`;
}

const PREAMBLE_CAP = 36 * 1024;

/**
 * The instruction block prepended to the current user message.
 * The model gets no system-prompt access to the tool list over the Web
 * channel, and the turn that asks for the call is where the instruction has
 * to be: it is repeated on every request because the Web endpoint keeps no
 * conversation state between calls.
 */
export function buildToolPreamble(specs, choice, { parallel = true } = {}) {
  if (!Array.isArray(specs) || !specs.length) return "";
  const mode = choice?.mode || "auto";
  let forced = "";
  if (mode === "forced" && choice.name) {
    const only = specs.filter((s) => s.name === choice.name);
    forced = only.length
      ? `This request requires the client tool "${choice.name}" — reply with only its <tool_call> block.`
      : `This request requires a client tool — reply with a <tool_call> block.`;
  } else if (mode === "required") {
    forced = "This request requires a client tool — reply with one or more <tool_call> block(s) only.";
  }

  const assemble = (specText, header) => [
    "[Client tool calling]",
    "The application you are assisting exposes the tools below; it executes them on the user's machine and returns each result as a [tool_result …] message.",
    "This channel has no native function-calling API — the <tool_call> marker below is the only way to invoke these tools.",
    "You cannot run these tools yourself and you have no other way to see the files, commands or state on the user's machine. Never invent, simulate or write a tool's output yourself.",
    "When the task needs one of them, reply with ONLY a block in this format (no other text):",
    '<tool_call>{"name":"<tool_name>","arguments":{<json arguments>}}</tool_call>',
    "Guidelines:",
    "- one block per call; several blocks are allowed for parallel calls;" + (parallel ? "" : " this request allows exactly one block per reply;"),
    '- "arguments" is a JSON object matching the parameters schema (! = required);',
    "- after a [tool_result …] message arrives, continue the task in plain text;",
    "- if no tool is needed, answer normally in plain text;",
    "- earlier [tool_result …] blocks may be truncated or omitted; when the task needs current file or command output, call the tools again instead of guessing from memory;",
    "- do not use markdown code fences around the block and do not add tags of your own;",
    forced,
    header,
    specText,
  ].filter(Boolean).join("\n");

  const compactSpecs = specs.map(compactToolLine).join("\n");
  const liteSpecs = specs.map((t) => `- ${t.name}: ${String(t.description || "(no description)").replace(/\s+/g, " ").trim().slice(0, 200)}`).join("\n");
  const namesSpecs = specs.map((t) => `- ${t.name}`).join("\n");
  const compactHeader = "Tools provided by the client (compact signatures; ! = required):";
  const liteHeader = "Tools provided by the client (parameter schemas omitted — use the tool name and reasonable arguments):";
  const namesHeader = "Tools provided by the client (names only — infer arguments from each tool's purpose):";

  const fullSpecs = specs.map((t) => `- ${t.name}: ${String(t.description || "(no description)").replace(/\s+/g, " ").trim()}\n  parameters: ${JSON.stringify(boundedParameters(t))}`).join("\n");
  let out = assemble(fullSpecs, "Tools provided by the client:");
  if (out.length > PREAMBLE_CAP) out = assemble(compactSpecs, compactHeader);
  if (out.length > PREAMBLE_CAP) out = assemble(liteSpecs, liteHeader);
  if (out.length > PREAMBLE_CAP) out = assemble(namesSpecs, namesHeader);
  return out;
}

// ---------------------------------------------------------------------------
// Streaming escape stripper (Web renderer wraps tag-like text in <escape>)

const ESCAPE_OPEN = "<escape>";
const ESCAPE_CLOSE = "</escape>";

function heldPrefixLen(buf, tag) {
  const max = Math.min(buf.length, tag.length - 1);
  for (let k = max; k >= 1; k--) {
    if (buf.endsWith(tag.slice(0, k))) return k;
  }
  return 0;
}

/**
 * Removes Web `<escape>…</escape>` wrappers from a text stream, including
 * tags split across deltas. Unclosed wrappers at end() are dropped; a bare
 * "<escape" at end() is ordinary text.
 */
export function createEscapeStripper() {
  let buf = "";
  let inside = false;
  const drain = (final) => {
    let out = "";
    for (;;) {
      if (!inside) {
        const i = buf.indexOf(ESCAPE_OPEN);
        if (i >= 0) {
          out += buf.slice(0, i);
          buf = buf.slice(i + ESCAPE_OPEN.length);
          inside = true;
          continue;
        }
        const hold = final ? 0 : heldPrefixLen(buf, ESCAPE_OPEN);
        out += buf.slice(0, buf.length - hold);
        buf = buf.slice(buf.length - hold);
        break;
      }
      // Inside a wrapper: keep the content, drop only the wrapper tags.
      const j = buf.indexOf(ESCAPE_CLOSE);
      if (j >= 0) {
        out += buf.slice(0, j);
        buf = buf.slice(j + ESCAPE_CLOSE.length);
        inside = false;
        continue;
      }
      const hold = final ? 0 : heldPrefixLen(buf, ESCAPE_CLOSE);
      out += buf.slice(0, buf.length - hold);
      buf = buf.slice(buf.length - hold);
      break;
    }
    return out;
  };
  return {
    push(delta) {
      buf += delta || "";
      return drain(false);
    },
    end() {
      const out = drain(true);
      buf = "";
      inside = false;
      return out;
    },
  };
}

// ---------------------------------------------------------------------------
// Web UI widget cleanup: <badge …>Success</badge>, <icon …/>, <escape>

const BADGE_OPEN = /<badge\b[^>]*>/i;
const BADGE_CLOSE = "</badge>";
const ICON_TAG = /<icon\b[^>]*\/?>(?:<\/icon>)?/i;

/** Streaming remover for Web UI decoration: <badge …>…</badge> wrappers and <icon …/> tags. */
export function createWidgetStripper() {
  let buf = "";
  let trimLead = false;
  const TAG_STARTS = ["<badge", "</badge>", "<icon"];
  const drain = (final) => {
    let out = "";
    for (;;) {
      const lower = buf.toLowerCase();
      const icon = ICON_TAG.exec(buf);
      const open = BADGE_OPEN.exec(buf);
      const closeAt = lower.indexOf(BADGE_CLOSE);
      const candidates = [];
      if (icon) candidates.push({ at: icon.index, len: icon[0].length, kind: "icon" });
      if (open) candidates.push({ at: open.index, len: open[0].length, kind: "open" });
      if (closeAt >= 0) candidates.push({ at: closeAt, len: BADGE_CLOSE.length, kind: "close" });
      if (!candidates.length) {
        if (trimLead) {
          // Drop the gap the badge opener (and its icon) left before the text.
          buf = buf.replace(/^[ \t]+/, "");
          if (!buf && !final) break;
          trimLead = false;
        }
        const hold = final ? 0 : Math.max(...TAG_STARTS.map((t) => heldPrefixLen(lower, t)));
        out += buf.slice(0, buf.length - hold);
        buf = buf.slice(buf.length - hold);
        break;
      }
      candidates.sort((a, b) => a.at - b.at);
      const hit = candidates[0];
      let segment = buf.slice(0, hit.at);
      if (trimLead && segment) {
        segment = segment.replace(/^[ \t]+/, "");
        if (segment) trimLead = false;
      }
      out += segment;
      buf = buf.slice(hit.at + hit.len);
      if (hit.kind === "open") trimLead = true;
    }
    return out;
  };
  return {
    push(delta) {
      buf += delta || "";
      return drain(false);
    },
    end() {
      const out = drain(true);
      buf = "";
      trimLead = false;
      return out;
    },
  };
}

// ---------------------------------------------------------------------------
// <tool_call> parser (incremental, split-delta safe)

/** Best-effort tool name out of a block that failed to parse. */
function guessName(json) {
  const m = /"name"\s*:\s*"([^"\\]{1,128})"/.exec(json);
  return m ? m[1] : "";
}

const CTRL_ESC = { "\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f" };

export function escapeRawControls(s) {
  let out = "";
  let inStr = false;
  let esc = false;
  for (const ch of s) {
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      else if (ch < " ") { out += CTRL_ESC[ch] ?? `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`; continue; }
    } else if (ch === '"') inStr = true;
    out += ch;
  }
  return out;
}

/** Double any backslash inside JSON strings that does not start a valid JSON escape. */
export function repairInvalidEscapes(s) {
  const SIMPLE = new Set(['"', "\\", "/", "b", "f", "n", "r", "t"]);
  let out = "";
  let inStr = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (!inStr) {
      if (ch === '"') inStr = true;
      out += ch;
      continue;
    }
    if (ch === '"') { inStr = false; out += ch; continue; }
    if (ch !== "\\") { out += ch; continue; }
    const nx = s[i + 1];
    const validU = nx === "u" && /^[0-9a-fA-F]{4}$/.test(s.slice(i + 2, i + 6));
    if (SIMPLE.has(nx) || validU) { out += ch + nx; i++; }
    else out += "\\\\";
  }
  return out;
}

function argsObject(args) {
  if (typeof args === "string" && args.trim()) {
    try {
      const v = JSON.parse(args);
      if (v && typeof v === "object") return v;
    } catch { /* free-form text */ }
    return { input: args };
  }
  return args && typeof args === "object" ? args : {};
}

/**
 * Salvage a call whose free-form `input` string contains unescaped double
 * quotes (a model writing a shell or JS snippet inside the JSON string and
 * forgetting to escape some quotes). Only used when strict JSON parsing fails
 * and the call has the `input` argument, which is how custom tools are called.
 * Returns `{ name, arguments: { input } }` or null.
 */
export function salvageFreeformInput(json) {
  const s = String(json ?? "");
  const nameMatch = /"name"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(s);
  if (!nameMatch) return null;
  const argStart = /"input"\s*:\s*"/.exec(s);
  if (!argStart) return null;
  const from = argStart.index + argStart[0].length;
  // The input string ends at the last quote followed only by closing braces
  // or by `, "<key>":` — inner quotes are content.
  let end = -1;
  for (let j = s.length - 1; j >= from; j--) {
    if (s[j] !== '"') continue;
    const rest = s.slice(j + 1);
    if (/^\s*}\s*\}?\s*$/.test(rest) || /^\s*,\s*"[A-Za-z_][A-Za-z0-9_]*"\s*:/.test(rest)) { end = j; break; }
  }
  if (end <= from) return null;
  const body = s.slice(from, end);
  if (!body.trim()) return null;
  // Decode as a JSON string body, treating bare quotes as content.
  let out = "";
  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (ch !== "\\") { out += ch; continue; }
    const nx = body[++i];
    if (nx === undefined) break;
    if (nx === "u" && /^[0-9a-fA-F]{4}$/.test(body.slice(i + 1, i + 5))) {
      out += String.fromCharCode(parseInt(body.slice(i + 1, i + 5), 16));
      i += 4;
    } else if (nx === "n") out += "\n";
    else if (nx === "t") out += "\t";
    else if (nx === "r") out += "\r";
    else if (nx === "b") out += "\b";
    else if (nx === "f") out += "\f";
    else out += nx;
  }
  const name = nameMatch[1].replace(/\\(.)/g, "$1");
  return { name, arguments: { input: out } };
}

/**
 * The first complete `{…}` object in `s` (string literals and escapes are
 * honoured), or null. Models sometimes close a block with one brace too many
 * (`{"name":"exec","arguments":{…}}}`), so the outer span `indexOf("{") …
 * lastIndexOf("}")` is not a valid object even though its first value is.
 */
function firstBalancedObject(s) {
  const start = s.indexOf("{");
  if (start < 0) return null;
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < s.length; i++) {
    const ch = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') inStr = true;
    else if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth === 0) return s.slice(start, i + 1);
    }
  }
  return null;
}

export function parseCall(json) {
  let obj;
  const a = json.indexOf("{");
  const b = json.lastIndexOf("}");
  const span = a >= 0 && b > a ? json.slice(a, b + 1) : null;
  const head = firstBalancedObject(json);
  for (const cand of [
    json.trim(), span, head,
    escapeRawControls(json.trim()), span && escapeRawControls(span), head && escapeRawControls(head),
    repairInvalidEscapes(json.trim()), span && repairInvalidEscapes(span), head && repairInvalidEscapes(head),
  ]) {
    if (!cand) continue;
    try { obj = JSON.parse(cand); break; } catch { /* next candidate */ }
  }
  if (obj === undefined) return salvageFreeformInput(json);
  const name = obj?.name ?? obj?.tool ?? obj?.function?.name;
  if (typeof name !== "string" || !name) return null;
  return { name, arguments: argsObject(obj.arguments ?? obj.args ?? obj.input ?? obj.parameters) };
}

/**
 * Incremental parser: feed text deltas, get back visible text and completed
 * tool calls. Blocks split across deltas are handled, including a tag split
 * mid-token (`<` + `tool_call>…`). Close tags inside JSON string literals are
 * ignored. A dangling <tool_call> at end() is salvaged when its JSON object is
 * complete; otherwise reported via `dropped` ('unterminated' / 'invalid').
 */
export function createToolCallParser() {
  let buf = "";
  let inBlock = false;
  let blockJson = "";
  let inStr = false;
  let esc = false;
  let dropped = false;
  let droppedName = "";
  const pending = [];

  const resetBlock = () => {
    inBlock = false;
    blockJson = "";
    inStr = false;
    esc = false;
  };

  const drain = (final = false) => {
    const text = [];
    const calls = [];
    for (;;) {
      if (!inBlock) {
        const at = buf.indexOf(OPEN_TAG);
        if (at < 0) {
          const hold = final ? 0 : heldPrefixLen(buf, OPEN_TAG);
          text.push(buf.slice(0, buf.length - hold));
          buf = buf.slice(buf.length - hold);
          break;
        }
        text.push(buf.slice(0, at));
        buf = buf.slice(at + OPEN_TAG.length);
        inBlock = true;
        blockJson = "";
        inStr = false;
        esc = false;
        continue;
      }
      let closeIdx = -1;
      let holdAt = -1;
      for (let i = 0; i < buf.length; i++) {
        if (!inStr) {
          if (buf.startsWith(CLOSE_TAG, i)) { closeIdx = i; break; }
          if (i > buf.length - CLOSE_TAG.length && CLOSE_TAG.startsWith(buf.slice(i))) { holdAt = i; break; }
          if (buf[i] === '"') inStr = true;
        } else if (esc) esc = false;
        else if (buf[i] === "\\") esc = true;
        else if (buf[i] === '"') inStr = false;
      }
      if (closeIdx < 0) {
        if (holdAt >= 0) {
          blockJson += buf.slice(0, holdAt);
          buf = buf.slice(holdAt);
        } else {
          blockJson += buf;
          buf = "";
        }
        break;
      }
      blockJson += buf.slice(0, closeIdx);
      buf = buf.slice(closeIdx + CLOSE_TAG.length);
      const raw = blockJson;
      resetBlock();
      const call = parseCall(raw);
      if (call) calls.push(call);
      else { dropped ||= "invalid"; droppedName ||= guessName(raw); }
    }
    return { text: text.join(""), calls };
  };

  return {
    push(delta) {
      if (!delta) return { text: "", calls: [] };
      buf += delta;
      const r = drain();
      for (const c of r.calls) pending.push(c);
      return r;
    },
    end() {
      const r = drain(true);
      for (const c of r.calls) pending.push(c);
      let tail = r.text;
      if (inBlock) {
        const raw = blockJson + buf;
        const salvaged = parseCall(raw);
        if (salvaged) {
          pending.push(salvaged);
          r.calls.push(salvaged);
        } else if (raw.includes("{") || /"name"\s*:/.test(raw)) {
          dropped ||= raw.includes(CLOSE_TAG) ? "invalid" : "unterminated";
          droppedName ||= guessName(raw);
        } else {
          // The text merely mentioned the tag; give it back.
          tail += OPEN_TAG + raw;
        }
        resetBlock();
        buf = "";
      } else if (buf) {
        tail += buf;
        buf = "";
      }
      return { text: tail, calls: r.calls, dropped: dropped || undefined, droppedName: droppedName || undefined };
    },
    get calls() { return pending; },
  };
}

// ---------------------------------------------------------------------------
// The bridge: one object per upstream call

/**
 * @param {object} opts
 * @param {Array} opts.tools raw client tools
 * @param {*} opts.toolChoice raw tool_choice
 * @param {boolean} [opts.parallel]
 */
export function createToolBridge({ tools, toolChoice, parallel = true } = {}) {
  const choice = normalizeToolChoice(toolChoice);
  let specs = normalizeToolSpecs(tools);
  if (choice.allowed) specs = specs.filter((s) => choice.allowed.has(s.name));
  const active = specs.length > 0 && choice.mode !== "none";
  const byName = new Map();
  const byLower = new Map();
  for (const s of specs) {
    byName.set(s.name, s);
    byLower.set(s.name.toLowerCase(), s);
    if (s.clientName) byLower.set(s.clientName.toLowerCase(), s);
  }
  const resolve = (name) => byName.get(name) ?? byLower.get(String(name || "").toLowerCase()) ?? null;

  if (!active) {
    return {
      active: false,
      specs,
      toolChoice: choice,
      preamble: "",
      push: (delta) => ({ text: delta || "", calls: [] }),
      end: () => ({ text: "", calls: [] }),
    };
  }

  const escape = createEscapeStripper();
  const parser = createToolCallParser();
  const widgets = createWidgetStripper();

  const map = (r) => ({
    text: widgets.push(r.text || ""),
    calls: (r.calls || []).map((c) => {
      const spec = resolve(c.name);
      return { name: spec ? spec.name : c.name, arguments: c.arguments ?? {}, spec };
    }),
  });

  return {
    active: true,
    specs,
    toolChoice: choice,
    preamble: buildToolPreamble(specs, choice, { parallel }),
    push(delta) {
      const unescaped = escape.push(delta);
      if (!unescaped) return { text: "", calls: [] };
      return map(parser.push(unescaped));
    },
    end() {
      const rest = escape.end();
      const a = parser.push(rest);
      const b = parser.end();
      const mappedA = map(a);
      const text = mappedA.text + widgets.push(b.text || "") + widgets.end();
      return {
        text,
        calls: [...mappedA.calls, ...(b.calls || []).map((c) => {
          const spec = resolve(c.name);
          return { name: spec ? spec.name : c.name, arguments: c.arguments ?? {}, spec };
        })],
        dropped: b.dropped,
        droppedName: b.droppedName,
      };
    },
  };
}

// ---------------------------------------------------------------------------
// Responses output items + tool result rendering

/**
 * A parsed call → a Responses output item in the shape the client declared.
 * Unknown names become plain function_call items so the client can return an
 * error result to the model.
 */
export function buildToolCallItem({ name, arguments: args, spec }) {
  const kind = spec?.kind ?? "function";
  const real = spec?.clientName ?? name;
  const callId = rid("call");
  const ns = spec?.namespace ? { namespace: spec.namespace } : {};
  if (kind === "custom") {
    const input = typeof args?.input === "string" ? args.input : JSON.stringify(args ?? {});
    return { id: rid("ctc"), type: "custom_tool_call", call_id: callId, name: real, ...ns, input, status: "completed" };
  }
  if (kind === "local_shell") {
    const command = Array.isArray(args?.command) ? args.command.map(String) : [String(args?.command ?? "")];
    return {
      id: rid("lsh"),
      type: "local_shell_call",
      call_id: callId,
      status: "completed",
      action: { type: "exec", command, ...(args?.workdir ? { workdir: String(args.workdir) } : {}) },
    };
  }
  const out = {
    id: rid("fc"),
    type: "function_call",
    call_id: callId,
    name: real,
    ...ns,
    ...(spec?.namespace ? { encrypted_function_args: [] } : {}),
    arguments: JSON.stringify(args ?? {}),
    status: "completed",
  };
  if (name === INVALID_CALL_TOOL && !spec) out.name = "gptfree_invalid_tool_call";
  return out;
}

/** Responses input items → the text shown to the Web model. */
export function renderFunctionCall(item) {
  const name = typeof item.namespace === "string" && item.namespace
    ? flatName(item.namespace, String(item.name ?? ""))
    : String(item.name ?? "tool");
  const args = typeof item.arguments === "string" ? item.arguments : JSON.stringify(item.arguments ?? {});
  return `[called tool ${name}(${args})]`;
}

export const TOOL_RESULT_CAP = 16 * 1024;

/** Keep head and tail of an oversized tool result and say what was cut. */
export function shrinkToolResult(text, max = TOOL_RESULT_CAP) {
  const body = String(text ?? "");
  if (body.length <= max) return body;
  const mark = `\n…[${body.length}-character result, middle omitted to fit the message size — re-run the tool with a narrower range if you need it]…\n`;
  const room = max - mark.length;
  if (room < 256) return `[${body.length}-character result omitted to fit the message size — re-run the tool if you need it]`;
  const head = Math.floor((room * 2) / 3);
  return body.slice(0, head) + mark + body.slice(body.length - (room - head));
}

export function renderFunctionCallOutput(item) {
  const callId = String(item.call_id || item.id || "").trim();
  const out = typeof item.output === "string" ? item.output : JSON.stringify(item.output ?? "");
  return `[tool_result${callId ? ` (${callId})` : ""}]:\n${shrinkToolResult(out)}`;
}
