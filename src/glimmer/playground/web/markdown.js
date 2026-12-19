// Small, dependency-free Markdown renderer for chat messages (works offline).
// Model output is untrusted: everything is HTML-escaped first; only http(s)/mailto links are allowed.
// Handles: fenced code (also unclosed while streaming), headings, lists (nested), quotes, tables,
// rules, paragraphs, inline code/bold/italic/strike/links. Includes a tiny syntax highlighter.
(function () {
  "use strict";
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // ---------------------------------------------------------------- inline
  function inline(src) {
    const stash = [];
    const keep = (html) => `\u0000${stash.push(html) - 1}\u0000`;
    let s = src.replace(/`([^`\n]+)`/g, (_, c) => keep(`<code>${esc(c)}</code>`));
    s = s.replace(/\[([^\]\n]+)\]\(((?:https?:\/\/|mailto:)[^\s)]+)\)/g,
      (_, t, u) => keep(`<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${esc(t)}</a>`));
    s = s.replace(/(^|[\s(])(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/g,
      (_, p, u) => p + keep(`<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${esc(u)}</a>`));
    s = esc(s);
    s = s.replace(/\*\*(?=\S)([^*\n]*?\S)\*\*/g, "<strong>$1</strong>")
         .replace(/__(?=\S)([^_\n]*?\S)__/g, "<strong>$1</strong>")
         .replace(/(^|[^*\w])\*(?=\S)([^*\n]*?\S)\*(?!\w)/g, "$1<em>$2</em>")
         .replace(/(^|[^_\w])_(?=\S)([^_\n]*?\S)_(?!\w)/g, "$1<em>$2</em>")
         .replace(/~~(?=\S)([^~\n]*?\S)~~/g, "<del>$1</del>");
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => stash[+i]);
  }

  // ---------------------------------------------------------------- syntax highlighting
  const KW = {
    py: "and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield self match case",
    js: "async await break case catch class const continue debugger default delete do else export extends false finally for function if import in instanceof let new null return static super switch this throw true try typeof undefined var void while with yield interface type enum implements",
    sh: "if then else elif fi for while do done case esac in function return export local echo exit source set unset cd sudo",
    c: "auto break case char const continue default do double else enum extern float for goto if inline int long register return short signed sizeof static struct switch typedef union unsigned void volatile while bool true false nullptr class public private protected template typename namespace using new delete virtual override fn let mut impl pub use mod match struct trait where func var package import go defer chan select range type map interface nil self Self",
  };
  const LANG = { python: "py", py: "py", javascript: "js", js: "js", typescript: "js", ts: "js", tsx: "js", jsx: "js", json: "js",
    bash: "sh", sh: "sh", zsh: "sh", shell: "sh", console: "sh", c: "c", cpp: "c", "c++": "c", h: "c", rust: "c", rs: "c",
    go: "c", java: "c", swift: "c", kotlin: "c", cs: "c", csharp: "c" };
  function highlight(code, lang) {
    const fam = LANG[(lang || "").toLowerCase()];
    if (!fam) return esc(code);
    const kw = new Set(KW[fam].split(" "));
    const lineComment = fam === "py" || fam === "sh" ? "#" : "//";
    const re = new RegExp(
      [
        fam === "py" ? '"""[\\s\\S]*?(?:"""|$)|\'\'\'[\\s\\S]*?(?:\'\'\'|$)' : "\\/\\*[\\s\\S]*?(?:\\*\\/|$)",
        "\"(?:\\\\.|[^\"\\\\\\n])*\"?|'(?:\\\\.|[^'\\\\\\n])*'?|`(?:\\\\.|[^`\\\\])*`?",
        (lineComment === "#" ? "#" : "\\/\\/") + "[^\\n]*",
        "\\b\\d[\\d_]*(?:\\.\\d+)?(?:e[+-]?\\d+)?\\b|\\b0x[\\da-f]+\\b",
        "[A-Za-z_$][\\w$]*",
      ].join("|"), "gi");
    let out = "", last = 0, m;
    while ((m = re.exec(code))) {
      const t = m[0];
      out += esc(code.slice(last, m.index));
      let cls = null;
      if (/^(\/\*|#|\/\/)/.test(t) && !(fam === "sh" && t.startsWith("#!") && false)) cls = "tk-com";
      else if (/^("""|'''|["'`])/.test(t)) cls = "tk-str";
      else if (/^\d|^0x/i.test(t)) cls = "tk-num";
      else if (kw.has(t)) cls = "tk-kw";
      else if (code[m.index + t.length] === "(") cls = "tk-fn";
      out += cls ? `<span class="${cls}">${esc(t)}</span>` : esc(t);
      last = m.index + t.length;
    }
    return out + esc(code.slice(last));
  }

  function codeBlock(code, lang, open) {
    const label = lang || "text";
    return `<div class="codeblock${open ? " streaming" : ""}"><div class="code-head"><span>${esc(label)}</span>` +
      `<button class="copy-code" type="button" aria-label="Copy code">Copy</button></div>` +
      `<pre><code>${highlight(code, lang)}</code></pre></div>`;
  }

  // ---------------------------------------------------------------- blocks
  const isFence = (l) => l.match(/^\s*(`{3,}|~{3,})\s*([\w+#.-]*)\s*$/);
  const isHr = (l) => /^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(l);
  const isList = (l) => l.match(/^(\s*)([-*+]|\d{1,3}[.)])\s+(.*)$/);
  const isTableSep = (l) => /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/.test(l);
  const splitRow = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());

  function parseList(lines, i) {
    const first = isList(lines[i]);
    const base = first[1].length;
    const ordered = /\d/.test(first[2]);
    const start = ordered ? parseInt(first[2], 10) : 1;
    let html = ordered ? `<ol${start !== 1 ? ` start="${start}"` : ""}>` : "<ul>";
    while (i < lines.length) {
      const m = isList(lines[i]);
      if (!m || m[1].length < base) {
        if (lines[i].trim() === "" && i + 1 < lines.length && isList(lines[i + 1]) && isList(lines[i + 1])[1].length >= base) { i++; continue; }
        break;
      }
      if (m[1].length > base) { const r = parseList(lines, i); html = html.replace(/<\/li>$/, "") + r.html + "</li>"; i = r.i; continue; }
      let body = m[3];
      i++;
      while (i < lines.length && lines[i].trim() !== "" && !isList(lines[i]) && /^\s{2,}/.test(lines[i])) { body += "\n" + lines[i].trim(); i++; }
      const task = body.match(/^\[([ xX])\]\s+(.*)$/s);
      html += task ? `<li class="task"><input type="checkbox" disabled${task[1] !== " " ? " checked" : ""}> ${inline(task[2])}</li>`
                   : `<li>${inline(body).replace(/\n/g, "<br>")}</li>`;
    }
    return { html: html + (ordered ? "</ol>" : "</ul>"), i };
  }

  function render(src) {
    const lines = (src || "").replace(/\r\n?/g, "\n").split("\n");
    let html = "", i = 0;
    while (i < lines.length) {
      const line = lines[i];
      let m;
      if ((m = isFence(line))) {
        const fence = m[1], lang = m[2];
        const body = [];
        i++;
        while (i < lines.length && !new RegExp(`^\\s*${fence[0]}{${fence.length},}\\s*$`).test(lines[i])) body.push(lines[i++]);
        const open = i >= lines.length;
        i++;
        html += codeBlock(body.join("\n"), lang, open);
        continue;
      }
      if (!line.trim()) { i++; continue; }
      if ((m = line.match(/^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/))) { const n = m[1].length; html += `<h${n}>${inline(m[2])}</h${n}>`; i++; continue; }
      if (isHr(line)) { html += "<hr>"; i++; continue; }
      if (/^\s*>/.test(line)) {
        const q = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) q.push(lines[i++].replace(/^\s*>\s?/, ""));
        html += `<blockquote>${render(q.join("\n"))}</blockquote>`;
        continue;
      }
      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const head = splitRow(line), align = splitRow(lines[i + 1]).map((c) => (c.startsWith(":") && c.endsWith(":") ? "center" : c.endsWith(":") ? "right" : ""));
        let t = "<div class=\"table-wrap\"><table><thead><tr>" + head.map((c, k) => `<th${align[k] ? ` style="text-align:${align[k]}"` : ""}>${inline(c)}</th>`).join("") + "</tr></thead><tbody>";
        i += 2;
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
          t += "<tr>" + splitRow(lines[i]).map((c, k) => `<td${align[k] ? ` style="text-align:${align[k]}"` : ""}>${inline(c)}</td>`).join("") + "</tr>";
          i++;
        }
        html += t + "</tbody></table></div>";
        continue;
      }
      if (isList(line)) { const r = parseList(lines, i); html += r.html; i = r.i; continue; }
      const para = [];
      while (i < lines.length && lines[i].trim() && !isFence(lines[i]) && !isHr(lines[i]) && !/^\s{0,3}#{1,6}\s/.test(lines[i]) &&
             !/^\s*>/.test(lines[i]) && !isList(lines[i]) && !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))) {
        para.push(lines[i++]);
      }
      html += `<p>${para.map(inline).join("<br>")}</p>`;
    }
    return html;
  }

  window.MD = { render, esc };
})();
