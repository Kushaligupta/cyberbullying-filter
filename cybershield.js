/**
 * CyberShield — Cyberbullying Detection Client
 * =============================================
 * Drop this snippet into any website to protect a chatbox.
 *
 * Usage:
 *   import { CyberShield } from './cybershield.js';
 *
 *   const shield = new CyberShield({
 *     apiUrl: 'https://your-api.com',
 *     apiKey: 'your-key',          // optional if you set API_KEY on server
 *     onBlock:  (result) => { ... },
 *     onWarn:   (result) => { ... },
 *     onFlag:   (result) => { ... },
 *   });
 *
 *   // In your send-message handler:
 *   const ok = await shield.check(messageText);
 *   if (ok) sendMessage(messageText);
 */

export class CyberShield {
  constructor({ apiUrl, apiKey = '', onBlock, onWarn, onFlag, onAllow } = {}) {
    if (!apiUrl) throw new Error('CyberShield: apiUrl is required');
    this.url     = apiUrl.replace(/\/$/, '') + '/v1/detect';
    this.apiKey  = apiKey;
    this.onBlock = onBlock  || (() => {});
    this.onWarn  = onWarn   || (() => {});
    this.onFlag  = onFlag   || (() => {});
    this.onAllow = onAllow  || (() => {});
  }

  /**
   * Analyse text before sending.
   * Returns true if the message is safe to send, false if it was blocked.
   */
  async check(text, context = '') {
    // Hard 2.5 s timeout — if the API hangs, abort and fail open so the
    // user's message is never permanently stuck waiting in the UI.
    const controller = new AbortController();
    const timeoutId  = setTimeout(() => controller.abort(), 2500);

    let result;
    try {
      const res = await fetch(this.url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(this.apiKey ? { 'X-Api-Key': this.apiKey } : {}),
        },
        body: JSON.stringify({ text, context }),
        signal: controller.signal,
      });
      clearTimeout(timeoutId);

      if (!res.ok) {
        console.warn('CyberShield: API error', res.status);
        return true; // fail open — don't block on API errors
      }
      result = await res.json();
    } catch (err) {
      clearTimeout(timeoutId);
      if (err.name === 'AbortError') {
        console.warn('CyberShield: request timed out after 2.5 s, failing open');
      } else {
        console.warn('CyberShield: network error', err);
      }
      return true; // fail open on timeout or any network error
    }

    const { action, label, confidence, severity } = result;

    if (action === 'block' || severity >= 5) {
      this.onBlock(result);
      return false;
    }
    if (action === 'warn') {
      this.onWarn(result);
      return true; // warn but still allow
    }
    if (action === 'flag_for_review') {
      this.onFlag(result);
      return true; // flag but still allow
    }
    this.onAllow(result);
    return true;
  }
}


/* ─── Plain JS example (no modules) ──────────────────────────────────────────

<script>
  const API = 'https://your-api.com/v1/detect';

  document.getElementById('send-btn').addEventListener('click', async () => {
    const text = document.getElementById('message-input').value;
    if (!text.trim()) return;

    try {
      const controller = new AbortController();
      setTimeout(() => controller.abort(), 2500);
      const res = await fetch(API, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
        signal: controller.signal,
      });
      const data = await res.json();

      if (data.is_bullying && data.severity >= 4) {
        alert('Your message was flagged for harmful content and was not sent.');
        return;
      }
      if (data.is_bullying) {
        const proceed = confirm(`This message may contain ${data.label} content. Send anyway?`);
        if (!proceed) return;
      }
      sendMessage(text);
    } catch {
      sendMessage(text); // fail open
    }
  });
</script>

─── ────────────────────────────────────────────────────────────────────────── */
