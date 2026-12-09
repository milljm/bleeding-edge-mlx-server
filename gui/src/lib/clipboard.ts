// Clipboard writes that work outside secure contexts: the GUI is served over
// plain HTTP, so when it is opened via a LAN IP (bind 0.0.0.0) the async
// navigator.clipboard API is unavailable and the legacy execCommand path is
// the only way to copy.

/** Copy `text` to the clipboard. Prefers the async Clipboard API, falls back
 * to a hidden textarea + execCommand for non-secure (plain-HTTP) origins.
 * Resolves to whether the copy succeeded. */
export async function copyText(text: string): Promise<boolean> {
  if (typeof navigator.clipboard?.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Permission or gesture rejection — try the legacy path below.
    }
  }
  return execCommandCopy(text);
}

function execCommandCopy(text: string): boolean {
  const area = document.createElement("textarea");
  area.value = text;
  // Offscreen and inert so selecting it never scrolls or zooms the page.
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.top = "0";
  area.style.left = "0";
  area.style.width = "1px";
  area.style.height = "1px";
  area.style.padding = "0";
  area.style.border = "none";
  area.style.outline = "none";
  area.style.boxShadow = "none";
  area.style.opacity = "0";
  document.body.appendChild(area);
  try {
    area.select();
    area.setSelectionRange(0, text.length); // iOS needs an explicit range
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    area.remove();
  }
}
