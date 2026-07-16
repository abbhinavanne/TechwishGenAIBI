/**
 * dev_autofill.js  —  DEV-ONLY Snowflake credential autofill
 * ============================================================
 * HOW TO ADD (2 lines in index.html, right before </body>):
 *
 *   <!-- DEV AUTOFILL: remove before production -->
 *   <script src="dev_autofill.js"></script>
 *
 * HOW TO REMOVE when testing is done:
 *   1. Delete this file.
 *   2. Remove those 2 lines from index.html.
 *   Done — nothing else touches existing code.
 *
 * WHAT IT DOES:
 *   • On page load, fills any Snowflake connection fields it can find.
 *   • Watches for the connect panel/modal opening (via MutationObserver)
 *     and re-fills whenever new fields appear.
 *   • Never interferes with saving, submitting, or navigation.
 *   • Logs clearly prefixed messages so you can see it working in DevTools.
 */

(function () {
  'use strict';

  // ── 1. DEFAULT CREDENTIALS ──────────────────────────────────────────────────
  // Edit here. Delete this file when you no longer need autofill.
  const DEFAULTS = {
    account:   'TCFIWLF-SJ78956',
    user:      'AKHILREDDY2',
    password:  'Reddy@1614421a',
    warehouse: 'COMPUTE_WH',
    database:  'HOSPITAL_DB',
    schema:    'PUBLIC',
    role:      'ACCOUNTADMIN',
  };

  // ── 2. FIELD RESOLVER ───────────────────────────────────────────────────────
  // Exact IDs confirmed from your DOM: sf-pw-* for Snowflake Password fields.
  const FIELD_SELECTORS = {
    account:   ['#sf-pw-account',   '#sf-sso-account',   '#sf-account',   '[placeholder*="account" i]'],
    user:      ['#sf-pw-user',      '#sf-sso-user',      '#sf-user',      '[placeholder*="company.com" i]'],
    password:  ['#sf-pw-password',  '#sf-password',      '[placeholder*="password" i]'],
    warehouse: ['#sf-pw-warehouse', '#sf-sso-warehouse', '#sf-warehouse', '[placeholder*="warehouse" i]'],
    database:  ['#sf-pw-database',  '#sf-sso-database',  '#sf-database',  '[placeholder*="prod_db" i]'],
    schema:    ['#sf-pw-schema',    '#sf-sso-schema',    '#sf-schema',    '[placeholder*="schema" i]'],
    role:      ['#sf-pw-role',      '#sf-sso-role',      '#sf-role',      '[placeholder*="analyst" i]'],
  };

  // ── 3. CORE FILL FUNCTION ───────────────────────────────────────────────────
  /**
   * Try to find and fill each credential field.
   * Only fills a field when it is currently empty (respects any user edits).
   * Returns the number of fields successfully filled.
   */
  function fillFields() {
    let filled = 0;

    for (const [key, selectors] of Object.entries(FIELD_SELECTORS)) {
      const value = DEFAULTS[key];
      if (!value) continue;

      for (const sel of selectors) {
        let el;
        try { el = document.querySelector(sel); } catch (_) { continue; }
        if (!el) continue;

        // Only fill when the field is empty — respect manual edits.
        if (el.value && el.value.trim() !== '') continue;

        el.value = value;

        // Fire both 'input' and 'change' so React/Vue/Angular state updates.
        el.dispatchEvent(new Event('input',  { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));

        filled++;
        console.debug(`[dev_autofill] filled "${key}" via "${sel}"`);
        break; // found the field for this key, move to next key
      }
    }

    if (filled > 0) {
      console.info(`[dev_autofill] Auto-filled ${filled} Snowflake credential field(s).`);
    }
    return filled;
  }

  // ── 4. SNOWFLAKE SOURCE SELECTOR ───────────────────────────────────────────
  /**
   * Your source is radio buttons with name="db-source".
   * This selects the "snowflake_password" radio automatically.
   */
  function selectSnowflakeSource() {
    // Target the snowflake_password radio button directly
    const pwRadio = document.querySelector('input[name="db-source"][value="snowflake_password"]');
    if (pwRadio && !pwRadio.checked) {
      pwRadio.checked = true;
      pwRadio.dispatchEvent(new Event('change', { bubbles: true }));
      console.info('[dev_autofill] Selected "snowflake_password" radio.');
    }
  }

  // ── 5. COMBINED RUN ─────────────────────────────────────────────────────────
  function run() {
    selectSnowflakeSource();
    // Small delay after source change so conditional fields can render.
    setTimeout(fillFields, 80);
  }

  // ── 6. OBSERVER: watch for panel/modal appearing ────────────────────────────
  /**
   * Many UIs show the connect panel dynamically (modal, drawer, tab).
   * MutationObserver detects when new nodes are added to the DOM and
   * re-triggers the fill so newly rendered fields get populated too.
   */
  const observer = new MutationObserver(function (mutations) {
    for (const m of mutations) {
      if (m.addedNodes.length === 0) continue;

      for (const node of m.addedNodes) {
        if (node.nodeType !== 1) continue; // only element nodes
        const hasInput = node.matches('input,select')
                      || node.querySelector('input, select');
        if (hasInput) {
          run();
          return; // one run per mutation batch is enough
        }
      }
    }
  });

  observer.observe(document.body, { childList: true, subtree: true });

  // ── 7. INTERCEPT "Connect" / "DB Connect" CLICKS ───────────────────────────
  document.addEventListener('click', function (e) {
    const el = e.target.closest('button, [role="button"], a, li');
    if (!el) return;

    const text = (el.textContent || '').trim().toLowerCase();
    const id   = (el.id || '').toLowerCase();
    const cls  = (el.className || '').toLowerCase();

    const looksLikeConnect = text.includes('connect')
                          || id.includes('connect')
                          || cls.includes('connect');
    if (looksLikeConnect) {
      run();
    }
  }, true /* capture phase */);

  // ── 8. INITIAL FILL on page load ────────────────────────────────────────────
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', run);
  } else {
    run(); // DOM already ready
  }

  console.info(
    '[dev_autofill] Loaded. Snowflake credentials will autofill on connect panel open.\n' +
    'Remove dev_autofill.js + its 2-line <script> tag to disable.'
  );
})();