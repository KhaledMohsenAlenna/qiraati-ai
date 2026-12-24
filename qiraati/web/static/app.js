/* Qiraati frontend: no framework, no build step. Audio is decoded and resampled in the browser to 16 kHz mono WAV
   (the model's input) for both recordings and uploads; the original AudioBuffer is kept for playback, so every
   finding's [t_start, t_end] can be replayed from what the user actually said. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const TARGET_SR = 16000;

// ------------------------------------------------------------------ i18n
const I18N = {
  ar: {
    skip: "تخطَّ إلى المحتوى", app_name: "قراءتي", app_tagline: "تصحيح التلاوة والقراءات وأحكام التجويد",
    tab_practice: "التدريب", tab_rules: "مرجع الأحكام", choose: "اختر الآية", reading: "القراءة (الرواية)", surah: "السورة",
    ayah: "الآية", mode: "درجة الصرامة", mode_gentle: "متسامح", mode_standard: "قياسي", mode_strict: "صارم",
    reciter: "عن القارئ (اختياري)", age: "العمر", voice: "الصوت", male: "رجل", female: "امرأة",
    record: "تسجيل", stop: "إيقاف", upload: "رفع ملف صوتي", play: "تشغيل", analyze: "حلِّل التلاوة",
    wave_empty: "سجّل تلاوتك أو اسحب ملفًا صوتيًا إلى هنا",
    demo_banner: "وضع العرض: نموذج الكلام غير محمَّل؛ النتائج مُركَّبة من النص المتوقَّع ولا تعكس تسجيلك.",
    m_accuracy: "الدقة العامة", m_accuracy_sub: "كلمات قُرئت كما كُتبت", m_match: "مطابقة القراءة",
    m_tajweed: "الالتزام بالتجويد", m_tajweed_sub: "من الأحكام التي أمكن الحكم عليها", m_gop: "جودة النطق (GoP)",
    m_gop_sub: "جودة نطق الحروف", detect_title: "اكتشاف القراءة", summary_title: "الملخّص", violations: "الملاحظات",
    f_issues: "ما يحتاج انتباهًا", f_all: "كل الأحكام", c_word: "الكلمة", c_rule: "الحكم", c_expected: "المطلوب",
    c_recited: "المسموع", c_time: "الموضع", c_status: "الحالة", c_tip: "كيف تصحّحه", tech: "تفاصيل تقنية",
    rules_title: "الأحكام المشمولة", rules_intro: "كل حكم يفحصه التطبيق، مجموعًا كما يدرّسه المعلّم، مع ما تطلبه كل قراءة.",
    madd_title: "مقادير المدود في كل قراءة (بالحركات)",
    footer: "الملاحظات وسيلة للتعلّم لا حكمٌ شرعي: تلقَّ القرآن دائمًا عن معلّم متقن. تُولَّد الملاحظات بنموذج ذكاء اصطناعي (quran-muaalem).",
    st_needs_correction: "يحتاج تصحيحًا", st_likely_needs_correction: "تنبيه للتدريب", st_likely_correct: "صحيح غالبًا",
    st_correct: "صحيح", st_uncertain: "غير مؤكَّد", st_not_assessed: "لم يُقيَّم", st_lahn: "خطأ في الحروف",
    auto: "اكتشاف تلقائي", madani: "العدّ المدني", kufan: "العدّ الكوفي",
    model_ready: "النموذج جاهز", model_loading: "جارٍ تحميل النموذج…", model_idle: "النموذج غير محمَّل",
    model_error: "تعذّر تحميل النموذج", model_demo: "وضع العرض", offline: "الخادم غير متاح",
    p_prepare: "تجهيز الصوت…", p_upload: "رفع التسجيل…", p_model_load: "تحميل نموذج الكلام (أول مرة قد يستغرق دقائق)…",
    p_listen: "الاستماع إلى التلاوة…", p_detect: "اكتشاف القراءة…", p_rules: "فحص أحكام التجويد…", p_done: "اكتمل",
    rec_denied: "لم يُسمح باستخدام الميكروفون.", rec_unsupported: "المتصفح لا يدعم التسجيل.",
    decode_fail: "تعذّرت قراءة الملف الصوتي.", too_long: "التسجيل أطول من الحدّ ({s} ثانية): سجّل آية واحدة.",
    too_short: "التسجيل قصير جدًّا.", net_error: "تعذّر الاتصال بالخادم.", eq_kufan: "= {r} في العدّ الكوفي",
    eq_madani: "= {r} في عدّ ورش المدني", eq_none: "لا تقابلها آية واحدة في العدّ الآخر",
    seconds: "ث", rerecord: "أعد التسجيل:", mismatch: "التسجيل لا يطابق هذه الآية في هذه القراءة. تأكّد من السورة والآية ومن نظام العدّ (ورش يعتمد العدّ المدني).",
    drill: "قراءة {r} في وضع التدريب: الأحكام الخاصة بها لم تُعايَر بعد على تسجيلات مراجَعة، فتظهر تنبيهاتٍ للتدريب لا أحكامًا نهائية.",
    hafs_uncal: "لم تُحمَّل معايرة حفص: كل النتائج تنبيهات للتدريب.",
    identical: "القراءات المتاحة تُقرأ هذه الآية بالنطق نفسه: لا شيء في الصوت يميّز بينها.",
    sounds_like: "يبدو تسجيلك أقرب إلى قراءة {r}.", same_as: "{a} و{b} تتفقان في هذه الآية.",
    favours: "يرجّح {r}", detect_none: "لا تختلف القراءات في هذه الآية.", graded_yes: "حكم مُعايَر", graded_no: "تنبيه غير مُعايَر",
    lahn_rule: "لحن جليّ (تغيير في الحروف أو الحركات)", lahn_cat: "سلامة القراءة",
    lahn_tip: "أعد قراءة الكلمة كما هي في المصحف قبل الانشغال بأحكام التجويد فيها.",
    k_substitution: "إبدال حرف", k_deletion: "حذف", k_insertion: "زيادة", k_haraka: "تغيير حركة",
    no_issues: "لا ملاحظات تحتاج انتباهًا. أحسنت!", no_items: "لا أحكام في هذا المقطع.",
    t_reading: "القراءة المستخدمة", t_timing: "زمن التحليل", t_audio: "الصوت", t_notes: "ملاحظات النظام",
    t_snr: "نسبة الإشارة إلى الضجيج", t_dur: "المدة", t_backend: "المحرّك", tag_reading: "خاص بالرواية",
    replay: "استمع", none: "—", file_loaded: "تم تحميل الملف", rec_saved: "تم حفظ التسجيل",
    tab_dashboard: "لوحة المتابعة", policy: "نوع الملاحظات", policy_practice: "تدريب: تنبيهات فقط",
    policy_strict: "صارم: أخطاء موثَّقة بالأحمر", upload: "رفع MP3 / WAV", mode: "حساسية الحكم",
    fix_title: "التصحيح كلمةً كلمة", c_reciter: "القارئ", you: "تلاوتك", reciter_btn: "القارئ",
    err_pct: "نسبة الخطأ", heard: "المسموع", expected: "المطلوب", at: "عند",
    ref_loading: "تجهيز مقطع القارئ…", ref_ready: "مقطع القارئ: {n}", ref_none: "لا يتوفر مقطع قارئ لهذه الكلمة",
    ref_blocked: "حفص يقرأ هذه الكلمة بخلاف شعبة: لا مقطع لها", fix_none: "لا كلمات تحتاج تصحيحًا في هذه التلاوة.",
    gate_verified: "معايَر وموثَّق", gate_calibrating: "قيد المعايرة", gate_unverified: "غير موثَّق",
    gate_strip_practice: "وضع التدريب: الملاحظات تنبيهات للتعلّم، لا أحكام نهائية.",
    gate_strip_cal: "{r}: قيد المعايرة / غير موثَّقة — لا تظهر أخطاء حمراء حتى تُعتمد المعايرة من مراجِع.",
    gate_strip_strict_off: "طلبتَ الوضع الصارم، لكن {r} غير موثَّقة المعايرة بعد: عُرضت الأخطاء تنبيهاتٍ للتدريب.",
    gate_strict_on: "الوضع الصارم مفعّل: الأخطاء الحمراء مدعومة بمعايرة موقَّعة.",
    gate_reasons: "الأسباب", k_sessions: "الجلسات", k_accuracy: "متوسط الدقة", k_accuracy_sub: "كلمات قُرئت كما كُتبت",
    k_tajweed: "متوسط التجويد", k_tajweed_sub: "أحكام صحيحة مما أمكن الحكم عليه", k_latency: "زمن التحليل (الوسيط)",
    d_breakdown: "حسب القراءة: متوسط الدقة", d_gate: "بوابة المعايرة",
    d_gate_intro: "لا تظهر الأخطاء الحمراء (الوضع الصارم) إلا لقراءة قيست معايرتها واعتمدها مراجِع.",
    d_recent: "آخر الجلسات", d_clear: "مسح السجل", d_local: "يُحفظ في هذا المتصفح فقط.",
    d_empty: "لا جلسات بعد: حلِّل تلاوة وستظهر هنا.", c_when: "الوقت", c_ayah: "الآية", c_reading: "القراءة",
    c_issues: "للمراجعة", c_mode: "الملاحظات", sessions_n: "{n} جلسة", last7: "{n} في آخر ٧ أيام",
    phone_title: "افتح على الهاتف", phone_scan: "امسح الرمز بكاميرا الهاتف (الشبكة نفسها).",
    phone_https: "الميكروفون على الهاتف يحتاج https: استعمل رابط https (اقبل تحذير الشهادة مرة واحدة)، أو ارفع ملفًا صوتيًا عبر http.",
    phone_no_https: "لتفعيل الميكروفون على الهاتف شغّل الخادم مع QIRAATI_HTTPS_PORT=8443 (انظر README). رفع الملفات يعمل دون ذلك.",
    phone_here: "أنت تتصفح من: {u}",
    mic_insecure: "الميكروفون يحتاج اتصالًا آمنًا (https أو localhost). على الهاتف افتح رابط https من زر الهاتف أعلاه، أو ارفع ملف MP3/WAV.",
    elapsed: "{s} ث", eta: "≈{s} ث متوقَّعة", mismatch_short: "لا تطابق الآية",
  },
  en: {
    skip: "Skip to content", app_name: "Qiraati", app_tagline: "Recitation, qira'at & tajweed feedback",
    tab_practice: "Practice", tab_rules: "Ahkam reference", choose: "Choose the ayah", reading: "Qira'ah (reading)",
    surah: "Surah", ayah: "Ayah", mode: "Strictness", mode_gentle: "Gentle", mode_standard: "Standard", mode_strict: "Strict",
    reciter: "About the reciter (optional)", age: "Age", voice: "Voice", male: "Male", female: "Female",
    record: "Record", stop: "Stop", upload: "Upload audio", play: "Play", analyze: "Analyze recitation",
    wave_empty: "Record your recitation or drop an audio file here",
    demo_banner: "Demo mode: the speech model is not loaded; results are synthesised from the expected text and do not reflect your audio.",
    m_accuracy: "Overall accuracy", m_accuracy_sub: "words read as written", m_match: "Qira'ah match",
    m_tajweed: "Tajweed compliance", m_tajweed_sub: "of the rules that could be judged", m_gop: "Pronunciation (GoP)",
    m_gop_sub: "goodness of pronunciation", detect_title: "Qira'ah detection", summary_title: "Summary", violations: "Findings",
    f_issues: "Needs attention", f_all: "All rules", c_word: "Word", c_rule: "Rule", c_expected: "Expected",
    c_recited: "Heard", c_time: "Where", c_status: "Status", c_tip: "How to fix", tech: "Technical details",
    rules_title: "Ahkam covered", rules_intro: "Every rule the app checks, grouped as a teacher would teach them, with what each reading expects.",
    madd_title: "Madd lengths by reading (counts)",
    footer: "Feedback is a study aid, not a ruling: always learn the Qur'an from a qualified teacher. Feedback is generated by an AI model (quran-muaalem).",
    st_needs_correction: "Needs correction", st_likely_needs_correction: "Practice hint", st_likely_correct: "Likely correct",
    st_correct: "Correct", st_uncertain: "Not sure", st_not_assessed: "Not assessed", st_lahn: "Letter error",
    auto: "Auto-detect", madani: "Madani count", kufan: "Kufan count",
    model_ready: "Model ready", model_loading: "Loading model…", model_idle: "Model not loaded",
    model_error: "Model failed to load", model_demo: "Demo mode", offline: "Server unreachable",
    p_prepare: "Preparing audio…", p_upload: "Uploading…", p_model_load: "Loading the speech model (first run can take minutes)…",
    p_listen: "Listening to the recitation…", p_detect: "Detecting the qira'ah…", p_rules: "Checking tajweed rules…", p_done: "Done",
    rec_denied: "Microphone permission was denied.", rec_unsupported: "This browser cannot record audio.",
    decode_fail: "Could not read that audio file.", too_long: "The recording is longer than the limit ({s} s): record one ayah.",
    too_short: "The recording is too short.", net_error: "Could not reach the server.", eq_kufan: "= {r} in the Kufan count",
    eq_madani: "= {r} in Warsh's Madani count", eq_none: "no single ayah matches it in the other count",
    seconds: "s", rerecord: "Please record again:", mismatch: "The recording does not match this ayah in this reading. Check the surah, the ayah and the numbering (Warsh uses the Madani count).",
    drill: "{r} runs in practice mode: its own rules are not yet calibrated on reviewed recordings, so they appear as practice hints, not final verdicts.",
    hafs_uncal: "No Hafs calibration is loaded: every result is a practice hint.",
    identical: "The available readings pronounce this ayah identically: nothing in the audio tells them apart.",
    sounds_like: "Your recording sounds closer to {r}.", same_as: "{a} and {b} read this ayah the same way.",
    favours: "favours {r}", detect_none: "The readings do not differ in this ayah.", graded_yes: "calibrated verdict", graded_no: "uncalibrated hint",
    lahn_rule: "Clear error (lahn jali): letters or vowels changed", lahn_cat: "Reading integrity",
    lahn_tip: "Re-read the word exactly as written in the mushaf before working on its tajweed.",
    k_substitution: "letter substituted", k_deletion: "something dropped", k_insertion: "something added", k_haraka: "vowel changed",
    no_issues: "Nothing needs attention. Well done!", no_items: "No rules in this passage.",
    t_reading: "Reading used", t_timing: "Analysis time", t_audio: "Audio", t_notes: "System notes",
    t_snr: "Signal-to-noise", t_dur: "Duration", t_backend: "Engine", tag_reading: "reading-specific",
    replay: "Listen", none: "—", file_loaded: "File loaded", rec_saved: "Recording saved",
    tab_dashboard: "Dashboard", policy: "Feedback", policy_practice: "Practice: hints only",
    policy_strict: "Strict: verified errors in red", upload: "Upload MP3 / WAV", mode: "Sensitivity",
    fix_title: "Corrections, word by word", c_reciter: "Reciter", you: "You", reciter_btn: "Reciter",
    err_pct: "error", heard: "Heard", expected: "Expected", at: "at",
    ref_loading: "Preparing the reciter clip…", ref_ready: "Reciter clip: {n}", ref_none: "No reciter clip for this word",
    ref_blocked: "Hafs reads this word differently from Shu'bah: no clip", fix_none: "No word needs correcting in this recitation.",
    gate_verified: "Calibrated & signed off", gate_calibrating: "Calibrating", gate_unverified: "Unverified",
    gate_strip_practice: "Practice mode: findings are learning hints, not final verdicts.",
    gate_strip_cal: "{r}: Calibrating / Unverified — no red errors until a reviewer signs off its calibration.",
    gate_strip_strict_off: "You asked for strict mode, but {r} has no signed-off calibration yet: errors are shown as practice hints.",
    gate_strict_on: "Strict mode is on: red errors are backed by a signed-off calibration.",
    gate_reasons: "Why", k_sessions: "Sessions", k_accuracy: "Average accuracy", k_accuracy_sub: "words read as written",
    k_tajweed: "Average tajweed", k_tajweed_sub: "rules judged correct", k_latency: "Analysis time (median)",
    d_breakdown: "By reading: average accuracy", d_gate: "Calibration gate",
    d_gate_intro: "Red (strict) errors appear only for a reading whose calibration is measured and signed off by a reviewer.",
    d_recent: "Recent sessions", d_clear: "Clear history", d_local: "Kept only in this browser.",
    d_empty: "No sessions yet: analyse a recitation and it will appear here.", c_when: "When", c_ayah: "Ayah", c_reading: "Reading",
    c_issues: "To review", c_mode: "Feedback", sessions_n: "{n} sessions", last7: "{n} in the last 7 days",
    phone_title: "Open on a phone", phone_scan: "Scan with the phone camera (same Wi-Fi).",
    phone_https: "Phones allow the microphone only over https: use the https link (accept the certificate warning once), or upload an audio file over http.",
    phone_no_https: "To use the microphone on a phone, start the server with QIRAATI_HTTPS_PORT=8443 (see the README). Uploading files works without it.",
    phone_here: "You are browsing from: {u}",
    mic_insecure: "The microphone needs a secure connection (https or localhost). On a phone, open the https link from the phone button above, or upload an MP3 / WAV file.",
    elapsed: "{s} s", eta: "≈{s} s expected", mismatch_short: "ayah mismatch",
  },
};
const READING_NAMES = {
  hafs_shatibiyya: { ar: "حفص عن عاصم", en: "Hafs from 'Asim" },
  warsh_azraq: { ar: "ورش عن نافع (طريق الأزرق)", en: "Warsh from Nafi' (al-Azraq)" },
  shuba_shatibiyya: { ar: "شعبة عن عاصم", en: "Shu'bah from 'Asim" },
};

const S = {
  lang: localStorage.getItem("q.lang") || "ar",
  theme: localStorage.getItem("q.theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
  readings: [], surahs: [], health: null, ayah: null, result: null, filter: "issues",
  audio: { buffer: null, wav: null, name: "" }, rec: null, player: null, busy: false, rulesCache: {},
  policy: localStorage.getItem("q.policy") || "practice", ref: null, refBuf: null, refKey: "",
  sessions: (() => { try { return JSON.parse(localStorage.getItem("q.sessions") || "[]"); } catch (e) { return []; } })(),
};
const MAX_SESSIONS = 200;

const t = (k, vars) => {
  let s = (I18N[S.lang] && I18N[S.lang][k]) ?? I18N.en[k] ?? k;
  if (vars) for (const [a, b] of Object.entries(vars)) s = s.replaceAll(`{${a}}`, b);
  return s;
};
const L = (ar, en) => (S.lang === "ar" ? ar : en) || ar || en || "";
const rname = (r) => (READING_NAMES[r] ? READING_NAMES[r][S.lang] : r);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (x, d = 0) => (x === null || x === undefined || Number.isNaN(x) ? null : Number(x).toFixed(d));
const digits = (s) => (S.lang === "ar" ? String(s).replace(/[0-9]/g, (d) => "٠١٢٣٤٥٦٧٨٩"[d]) : String(s));
const fmtTime = (s) => { if (s == null) return ""; const m = Math.floor(s / 60); const r = (s - 60 * m).toFixed(1).padStart(4, "0"); return `${m}:${r}`; };

function toast(msg, ms = 2600) {
  const el = $("#toast"); el.textContent = msg; el.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (el.hidden = true), ms);
}

// ------------------------------------------------------------------ API
async function api(path, opts = {}) {
  let res;
  try { res = await fetch(path, opts); } catch (e) { throw new Error(t("net_error")); }
  let body = null;
  try { body = await res.json(); } catch (e) { /* non-JSON */ }
  if (!res.ok) {
    const d = body && (body.detail ?? body.error);
    const msg = Array.isArray(d) ? d.map((x) => x.msg || JSON.stringify(x)).join("; ") : d || `HTTP ${res.status}`;
    const err = new Error(msg); err.status = res.status; throw err;
  }
  return body;
}

// ------------------------------------------------------------------ language & theme
function applyLang() {
  const html = document.documentElement;
  html.lang = S.lang; html.dir = S.lang === "ar" ? "rtl" : "ltr";
  $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $("#langBtn").textContent = S.lang === "ar" ? "EN" : "ع";
  $("#langBtn").setAttribute("aria-label", S.lang === "ar" ? "English" : "العربية");
  if (S.rec) $("#recLabel").textContent = t("stop");
  fillReadingSelects(); fillSurahs(false); renderAyahHeader(); renderHealth(); renderAudioInfo();
  if (S.result) renderResult(S.result); else renderPlainAyah();
  if (!$("#view-rules").hidden) loadRules();
  $("#policySel").value = S.policy; renderGateNote(); renderDashboard(); renderMicHelp();
}
function applyTheme() {
  document.documentElement.dataset.theme = S.theme;
  drawWave();
}

// ------------------------------------------------------------------ selectors
function fillReadingSelects() {
  const sel = $("#readingSel"), cur = sel.value || localStorage.getItem("q.reading") || "auto";
  sel.innerHTML = `<option value="auto">${esc(t("auto"))}</option>` +
    S.readings.map((r) => `<option value="${r.name}">${esc(rname(r.name))}</option>`).join("");
  sel.value = [...sel.options].some((o) => o.value === cur) ? cur : "auto";
  const rs = $("#rulesReadingSel"), rc = rs.value || "auto";
  rs.innerHTML = `<option value="auto">${esc(S.lang === "ar" ? "كل القراءات" : "All readings")}</option>` +
    S.readings.map((r) => `<option value="${r.name}">${esc(rname(r.name))}</option>`).join("");
  rs.value = rc;
  renderReadingNote();
}
const selReading = () => $("#readingSel").value;
const baseReading = () => (selReading() === "auto" ? "hafs_shatibiyya" : selReading());
const isMadani = (r = baseReading()) => r === "warsh_azraq";

function fillSurahs(keepAyah = true) {
  const sel = $("#surahSel"), cur = Number(sel.value || localStorage.getItem("q.sura") || 1);
  sel.innerHTML = S.surahs.map((s) => `<option value="${s.number}">${digits(s.number)}. ${esc(S.lang === "ar" ? s.name_ar : s.name_en)}${S.lang === "ar" ? "" : " · " + esc(s.name_ar)}</option>`).join("");
  sel.value = cur;
  fillAyat(keepAyah ? Number($("#ayahSel").value || localStorage.getItem("q.aya") || 1) : Number($("#ayahSel").value || localStorage.getItem("q.aya") || 1));
}
function fillAyat(want) {
  const s = S.surahs[Number($("#surahSel").value) - 1];
  if (!s) return;
  const n = isMadani() ? s.ayat_warsh || s.ayat : s.ayat;
  const a = Math.min(Math.max(1, want || 1), n);
  $("#ayahSel").innerHTML = Array.from({ length: n }, (_, i) => `<option value="${i + 1}">${digits(i + 1)}</option>`).join("");
  $("#ayahSel").value = a;
}
function renderReadingNote() {
  const r = selReading(), spec = S.readings.find((x) => x.name === r);
  let s = "";
  if (r === "auto") s = S.lang === "ar" ? "تُختار الآية بالعدّ الكوفي (حفص وشعبة)، ويُكتشف من التسجيل أقربُ القراءات إليه." : "Ayat are numbered in the Kufan count (Hafs, Shu'bah); the closest reading is detected from the recording.";
  else if (spec) s = `${spec.qari} · ${spec.rawi} — ${t(spec.numbering)}` + (spec.graded ? "" : S.lang === "ar" ? " — وضع التدريب" : " — practice mode");
  $("#readingNote").textContent = s;
  renderGateNote();
}

// ------------------------------------------------------------------ calibration gate
const gateOf = (name) => (S.readings.find((x) => x.name === name) || {}).gate || null;
const GATE_ICON = { verified: "✓", calibrating: "◐", unverified: "!" };
function gateBadge(g) {
  const st = (g && g.status) || "unverified";
  return `<span class="gbadge g-${st}"><span aria-hidden="true">${GATE_ICON[st]}</span> ${esc(t("gate_" + st))}</span>`;
}
function renderGateNote() {
  const el = $("#gateNote"); if (!el) return;
  const r = selReading();
  const names = r === "auto" ? S.readings.map((x) => x.name) : [r];
  el.innerHTML = names.map((n) => `<span class="gnote">${r === "auto" ? esc(rname(n)) + " " : ""}${gateBadge(gateOf(n))}</span>`).join("");
}

async function onReadingChange() {
  const prevMadani = S.ayah ? S.ayah.reading === "warsh_azraq" : false;
  localStorage.setItem("q.reading", selReading());
  if (prevMadani !== isMadani() && S.ayah && S.ayah.equivalent && S.ayah.equivalent.ayat.length === 1) {
    const [s, a] = S.ayah.equivalent.ayat[0];
    $("#surahSel").value = s; fillAyat(a);
  } else fillAyat(Number($("#ayahSel").value));
  renderReadingNote(); clearResult(); await loadAyah();
}

async function loadAyah() {
  const sura = Number($("#surahSel").value), aya = Number($("#ayahSel").value);
  if (!sura || !aya || !S.surahs.length) return;           // index not loaded yet
  localStorage.setItem("q.sura", sura); localStorage.setItem("q.aya", aya);
  const reading = baseReading();
  try {
    S.ayah = await api(`/api/ayah?sura=${sura}&aya=${aya}&reading=${reading}`);
  } catch (e) { S.ayah = null; showError(e.message); return; }
  renderAyahHeader();
  if (!S.result) renderPlainAyah();
}
function renderAyahHeader() {
  if (!S.ayah) { $("#ayahTitle").textContent = ""; $("#ayahEquiv").textContent = ""; return; }
  const s = S.surahs[S.ayah.sura - 1];
  $("#ayahTitle").textContent = `${S.lang === "ar" ? "سورة " + s.name_ar : s.name_en} · ${digits(S.ayah.sura)}:${digits(S.ayah.aya)}`;
  const eq = S.ayah.equivalent;
  let txt = "";
  if (eq) {
    if (!eq.ayat.length) txt = t("eq_none");
    else {
      const same = eq.ayat.length === 1 && eq.ayat[0][0] === S.ayah.sura && eq.ayat[0][1] === S.ayah.aya;
      if (!same) txt = t(eq.numbering === "kufan" ? "eq_kufan" : "eq_madani", { r: eq.ayat.map(([a, b]) => `${digits(a)}:${digits(b)}`).join("، ") });
    }
  }
  $("#ayahEquiv").textContent = txt;
}
function renderPlainAyah() {
  const box = $("#ayahText"); box.innerHTML = "";
  if (!S.ayah) return;
  S.ayah.words.forEach((w) => { const sp = document.createElement("span"); sp.className = "w"; sp.textContent = w; box.appendChild(sp); });
  const n = document.createElement("span"); n.className = "ayah-num"; n.textContent = `﴿${"٠١٢٣٤٥٦٧٨٩".length && String(S.ayah.aya).replace(/[0-9]/g, (d) => "٠١٢٣٤٥٦٧٨٩"[d])}﴾`;
  box.appendChild(n);
  $("#legend").hidden = true;
}

// ------------------------------------------------------------------ health
async function pollHealth() {
  try { S.health = await api("/api/health"); } catch (e) { S.health = null; }
  renderHealth();
  const m = S.health && S.health.engine.model;
  setTimeout(pollHealth, m === "loading" || m === "idle" ? 3000 : 30000);
}
function renderHealth() {
  const pill = $("#modelPill"), txt = $("#modelText");
  pill.className = "pill";
  if (!S.health) { pill.classList.add("error"); txt.textContent = t("offline"); return; }
  const e = S.health.engine;
  const map = { ready: ["ready", "model_ready"], loading: ["loading", "model_loading"], idle: ["loading", "model_idle"],
    error: ["error", "model_error"], synthetic: ["demo", "model_demo"] };
  const [cls, key] = map[e.model] || ["", "model_idle"];
  pill.classList.add(cls); txt.textContent = t(key);
  pill.title = e.error || `${e.backend} · ${e.device || "cpu"}`;
  $("#demoBanner").hidden = e.model !== "synthetic";
}

// ------------------------------------------------------------------ audio: decode, resample, WAV
let _ctx = null;
const ctx = () => (_ctx ||= new (window.AudioContext || window.webkitAudioContext)());

async function decodeBlob(blob) {
  const buf = await blob.arrayBuffer();
  return await ctx().decodeAudioData(buf.slice(0));
}
async function toMono16k(buffer) {
  const len = Math.max(1, Math.ceil(buffer.duration * TARGET_SR));
  const off = new OfflineAudioContext(1, len, TARGET_SR);
  const src = off.createBufferSource(); src.buffer = buffer; src.connect(off.destination); src.start();
  const out = await off.startRendering();
  return out.getChannelData(0);
}
function encodeWav(samples, sr = TARGET_SR) {
  const b = new ArrayBuffer(44 + samples.length * 2), v = new DataView(b);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data");
  v.setUint32(40, samples.length * 2, true);
  for (let i = 0, o = 44; i < samples.length; i++, o += 2) {
    const s = Math.max(-1, Math.min(1, samples[i])); v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([b], { type: "audio/wav" });
}
function renderAudioInfo() {
  const b = S.audio.buffer;
  $("#audioInfo").textContent = b ? `${S.audio.name ? S.audio.name + " · " : ""}${digits(b.duration.toFixed(1))} ${t("seconds")}` : "";
}
async function setAudio(blob, name) {
  hideError(); stopPlayback();
  let buffer;
  try { buffer = await decodeBlob(blob); } catch (e) { showError(t("decode_fail")); return; }
  const lim = S.health ? S.health.limits : { max_seconds: 120, min_seconds: 0.5 };
  if (buffer.duration > lim.max_seconds) { showError(t("too_long", { s: lim.max_seconds })); return; }
  if (buffer.duration < lim.min_seconds) { showError(t("too_short")); return; }
  const mono = await toMono16k(buffer);
  S.audio = { buffer, wav: encodeWav(mono), name };
  renderAudioInfo();
  $("#playBtn").disabled = false; $("#analyzeBtn").disabled = false;
  $("#waveEmpty").hidden = true; $("#dropZone").classList.add("has");
  clearResult(); computePeaks(); drawWave();
}

// ------------------------------------------------------------------ recording
async function toggleRecord() {
  if (S.rec) { S.rec.recorder.stop(); return; }
  if (!navigator.mediaDevices || !window.MediaRecorder) { showError(t("rec_unsupported")); return; }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  } catch (e) { showError(t("rec_denied")); return; }
  hideError(); stopPlayback();
  const mime = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4", ""].find((m) => !m || MediaRecorder.isTypeSupported(m));
  const recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const chunks = [];
  const an = ctx().createAnalyser(); an.fftSize = 1024;
  const srcNode = ctx().createMediaStreamSource(stream); srcNode.connect(an);
  S.rec = { recorder, stream, an, levels: [], t0: performance.now() };
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = async () => {
    stream.getTracks().forEach((tr) => tr.stop()); srcNode.disconnect();
    const lim = S.health ? S.health.limits.max_seconds : 120;
    S.rec = null; $("#recBtn").classList.remove("on"); $("#recLabel").textContent = t("record"); $("#recTime").hidden = true;
    const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    await setAudio(blob, ""); if (S.audio.buffer) toast(t("rec_saved"));
    void lim;
  };
  recorder.start(250);
  $("#recBtn").classList.add("on"); $("#recLabel").textContent = t("stop"); $("#recTime").hidden = false;
  $("#waveEmpty").hidden = true;
  const data = new Uint8Array(an.fftSize);
  const tick = () => {
    if (!S.rec) return;
    an.getByteTimeDomainData(data);
    let peak = 0; for (const x of data) peak = Math.max(peak, Math.abs(x - 128) / 128);
    S.rec.levels.push(peak);
    const sec = (performance.now() - S.rec.t0) / 1000;
    $("#recTime").textContent = fmtTime(sec).replace(/\.\d$/, "");
    const lim = S.health ? S.health.limits.max_seconds : 120;
    if (sec >= lim) { S.rec.recorder.stop(); return; }
    drawLive(); requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ waveform
let PEAKS = null;
function computePeaks() {
  const b = S.audio.buffer; if (!b) { PEAKS = null; return; }
  const ch = b.getChannelData(0), cols = 1600, step = Math.max(1, Math.floor(ch.length / cols));
  PEAKS = new Float32Array(cols * 2);
  for (let c = 0; c < cols; c++) {
    let lo = 1, hi = -1;
    for (let i = c * step, e = Math.min(ch.length, i + step); i < e; i++) { const x = ch[i]; if (x < lo) lo = x; if (x > hi) hi = x; }
    PEAKS[2 * c] = lo; PEAKS[2 * c + 1] = hi;
  }
}
function canvasCtx() {
  const cv = $("#wave"), dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  return [g, w, h];
}
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function drawLive() {
  const [g, w, h] = canvasCtx(), lv = S.rec.levels, n = Math.floor(w / 3), start = Math.max(0, lv.length - n);
  g.fillStyle = css("--red");
  for (let i = start; i < lv.length; i++) { const x = (i - start) * 3, a = Math.max(1, lv[i] * h * 0.9); g.fillRect(x, (h - a) / 2, 2, a); }
}
function drawWave(playhead = null) {
  if (S.rec) return;
  const [g, w, h] = canvasCtx();
  if (!PEAKS || !S.audio.buffer) return;
  const dur = S.audio.buffer.duration, X = (s) => (s / dur) * w;
  // findings ranges under the waveform
  if (S.result && S.result.items) {
    for (const it of visibleItems(true)) {
      if (it.t_start == null || it.t_end == null) continue;
      const col = it.state === "needs_correction" || it.state === "lahn" ? css("--red") : css("--amber");
      g.fillStyle = col + "33"; g.fillRect(X(it.t_start), 0, Math.max(2, X(it.t_end) - X(it.t_start)), h);
    }
  }
  if (S.sel) { g.fillStyle = css("--primary") + "40"; g.fillRect(X(S.sel[0]), 0, Math.max(2, X(S.sel[1]) - X(S.sel[0])), h); }
  const cols = PEAKS.length / 2, mid = h / 2;
  g.fillStyle = css("--primary");
  for (let x = 0; x < w; x++) {
    const c = Math.floor((x / w) * cols), lo = PEAKS[2 * c], hi = PEAKS[2 * c + 1];
    g.fillRect(x, mid - hi * mid * 0.92, 1, Math.max(1, (hi - lo) * mid * 0.92));
  }
  if (playhead != null) { g.fillStyle = css("--text"); g.fillRect(X(playhead), 0, 2, h); }
}

// ------------------------------------------------------------------ playback
function play(from = 0, to = null) {
  stopPlayback();
  const b = S.audio.buffer; if (!b) return;
  const c = ctx(); if (c.state === "suspended") c.resume();
  const src = c.createBufferSource(); src.buffer = b; src.connect(c.destination);
  const start = Math.max(0, from - 0.15), end = to == null ? b.duration : Math.min(b.duration, to + 0.15);
  src.start(0, start, end - start);
  S.player = { src, t0: c.currentTime, start, end };
  $("#playBtn").classList.add("on");
  src.onended = () => { if (S.player && S.player.src === src) stopPlayback(); };
  const tick = () => {
    if (!S.player || S.player.src !== src) return;
    drawWave(S.player.start + (c.currentTime - S.player.t0)); requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
function stopPlayback() {
  if (S.player) { try { S.player.src.stop(); } catch (e) { /* already stopped */ } S.player = null; }
  $("#playBtn").classList.remove("on"); drawWave();
}

// ------------------------------------------------------------------ analysis
function setProgress(key, pct) {
  $("#progress").hidden = false; $("#progressText").textContent = t(key); $("#progressBar").style.width = `${pct}%`;
}
async function analyze() {
  if (!S.audio.wav || S.busy) return;
  if (!S.ayah) { showError(S.lang === "ar" ? "اختر السورة والآية أولًا." : "Choose the surah and ayah first."); return; }
  S.busy = true; hideError(); clearResult(); stopPlayback();
  $("#analyzeBtn").disabled = true; $("#recBtn").disabled = true;
  const fd = new FormData();
  fd.append("audio", S.audio.wav, "recording.wav");
  fd.append("sura", $("#surahSel").value); fd.append("aya", $("#ayahSel").value);
  fd.append("reading", selReading()); fd.append("mode", $("#modeSel").value); fd.append("gender", $("#genderSel").value);
  fd.append("policy", S.policy);
  const prior = maddPrior(selReading());
  if (prior) fd.append("madd_scale", String(prior));
  if ($("#ageInp").value) fd.append("age", $("#ageInp").value);
  const modelCold = S.health && ["idle", "loading"].includes(S.health.engine.model);
  const steps = modelCold ? [["p_upload", 6], ["p_model_load", 20], ["p_listen", 55], ["p_detect", 75], ["p_rules", 88]]
    : [["p_upload", 8], ["p_listen", 30], ["p_detect", 62], ["p_rules", 82]];
  let i = 0; setProgress(...steps[0]);
  const timer = setInterval(() => { if (i < steps.length - 1) setProgress(...steps[++i]); }, modelCold ? 9000 : 3500);
  const t0 = performance.now(), eta = estimateSeconds(S.audio.buffer ? S.audio.buffer.duration : 0);
  const clock = setInterval(() => {
    const sec = Math.round((performance.now() - t0) / 1000);
    $("#progressTime").textContent = digits(t("elapsed", { s: sec })) + (eta ? " · " + digits(t("eta", { s: eta })) : "");
  }, 500);
  try {
    const r = await api("/api/assess", { method: "POST", body: fd });
    setProgress("p_done", 100);
    S.result = r; saveSession(r); rememberMaddStyle(r); renderResult(r); loadReference(r);
    $(".ayah-card").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    showError(e.message);
  } finally {
    clearInterval(timer); clearInterval(clock); $("#progressTime").textContent = ""; S.busy = false;
    $("#analyzeBtn").disabled = !S.audio.wav; $("#recBtn").disabled = false; renderMicHelp();
    setTimeout(() => ($("#progress").hidden = true), 600);
    pollHealthOnce();
  }
}
// Per-speaker madd style (qiraati.madd_norm): this browser stands for one reader. The running mean of the clip-level
// style of earlier recordings is sent back as a prior; it can only withdraw uncalibrated over-length hints.
function maddStyles() { try { return JSON.parse(localStorage.getItem("q.maddStyle") || "{}"); } catch (e) { return {}; } }
function maddPrior(reading) {
  const s = maddStyles()[reading];
  return s && s.n > 0 && isFinite(s.scale) && s.scale >= 0.5 && s.scale <= 3 ? Math.round(s.scale * 1000) / 1000 : null;
}
function rememberMaddStyle(r) {
  const cs = r && r.madd_style && r.madd_style.clip_scale;
  if (!cs || r.ayah_mismatch || r.status !== "ok" || !r.reading_used) return;
  const all = maddStyles(), cur = all[r.reading_used] || { scale: 0, n: 0 }, n = Math.min(cur.n, 9);
  all[r.reading_used] = { scale: (cur.scale * n + Math.min(3, Math.max(0.5, cs))) / (n + 1), n: n + 1 };
  localStorage.setItem("q.maddStyle", JSON.stringify(all));
}
async function pollHealthOnce() { try { S.health = await api("/api/health"); renderHealth(); } catch (e) { /* shown by poller */ } }

function clearResult() {
  S.result = null; S.sel = null; S.ref = null; $("#results").hidden = true; $("#inlineFix").hidden = true;
  $("#gateStrip").hidden = true; renderPlainAyah(); drawWave();
}
// expected seconds for an analysis, from this browser's own history (seconds of compute per second of audio)
function estimateSeconds(dur) {
  const xs = S.sessions.filter((x) => x.ms && x.dur).map((x) => x.ms / 1000 / x.dur).sort((a, b) => a - b);
  if (!dur || xs.length < 2) return null;
  return Math.max(1, Math.round(xs[Math.floor(xs.length / 2)] * dur));
}
function showError(msg) { const b = $("#errorBox"); b.textContent = msg; b.hidden = false; }
function hideError() { $("#errorBox").hidden = true; }

// ------------------------------------------------------------------ results
function lahnRows(r) {
  return (r.integrity || []).map((x) => {
    const w = (r.words || [])[x.word_index] || {};
    return { lahn: true, index: `l${x.word_index}`, word_index: x.word_index, word: x.word, state: "lahn",
      rule_name_ar: t("lahn_rule"), rule_name_en: I18N.en.lahn_rule, category_ar: I18N.ar.lahn_cat, category_en: I18N.en.lahn_cat,
      expected_ar: x.word, expected_en: x.word, recited_ar: I18N.ar["k_" + x.kind] || x.kind, recited_en: I18N.en["k_" + x.kind] || x.kind,
      tip_ar: x.feedback_ar || I18N.ar.lahn_tip, tip_en: I18N.en.lahn_tip, t_start: w.t_start, t_end: w.t_end, graded: false };
  });
}
function visibleItems(issuesOnly = S.filter === "issues") {
  const r = S.result; if (!r) return [];
  const all = [...lahnRows(r), ...(r.items || [])];
  const keep = issuesOnly ? all.filter((i) => ["needs_correction", "likely_needs_correction", "lahn"].includes(i.state)) : all;
  return keep.sort((a, b) => a.word_index - b.word_index || (a.t_start ?? 0) - (b.t_start ?? 0));
}

function renderResult(r) {
  $("#results").hidden = false;
  renderBanners(r);
  const rer = r.status === "rerecord" && !(r.items && r.items.length);
  $$(".metrics, .grid-res, #results > .card, .notes-card").forEach((el) => (el.hidden = rer));
  renderTech(r);
  if (rer) { renderPlainAyah(); return; }
  renderMetrics(r); renderDetection(r); renderSummary(r); renderHighlighted(r); renderTable(); renderInlineFix(); drawWave();
}

function renderGateStrip(r) {
  const el = $("#gateStrip"), g = r.gate;
  if (!g) { el.hidden = true; return; }
  let msg = "", cls = "warn";
  if (g.strict_active) { msg = t("gate_strict_on"); cls = "ok"; }
  else if (g.policy === "strict") msg = t("gate_strip_strict_off", { r: rname(r.reading_used) });
  else if (g.status !== "verified") msg = t("gate_strip_cal", { r: rname(r.reading_used) });
  else { msg = t("gate_strip_practice"); cls = "info"; }
  el.className = `banner ${cls} gate-strip`;
  el.innerHTML = `${gateBadge(g)} <span>${esc(msg)}</span>` + ((g.reasons || []).length && !g.strict_active
    ? `<details><summary>${esc(t("gate_reasons"))}</summary><ul>${g.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>` : "");
  el.hidden = false;
}

// ------------------------------------------------------------------ inline correction under the ayah
function wordFindings(r, w) {
  const its = (r.items || []).filter((i) => i.word_index === w && ["needs_correction", "likely_needs_correction"].includes(i.state));
  const lahn = (r.integrity || []).find((x) => x.word_index === w);
  return { its, lahn };
}
function renderInlineFix() {
  const r = S.result, box = $("#fixList");
  if (!r || !r.words) { $("#inlineFix").hidden = true; return; }
  renderGateStrip(r);
  const flagged = r.words.filter((w) => (w.severity || 0) >= 3);
  $("#inlineFix").hidden = false;
  renderRefStatus();
  if (!flagged.length) { box.innerHTML = `<p class="empty">${esc(t("fix_none"))}</p>`; return; }
  box.innerHTML = flagged.map((w) => {
    const { its, lahn } = wordFindings(r, w.index);
    const err = w.gop_score != null ? Math.max(0, Math.min(100, Math.round(100 - w.gop_score))) : null;
    const sev = (w.severity || 0) >= 4 ? "needs_correction" : "likely_needs_correction";
    const rows = [];
    if (lahn) rows.push(`<div class="fx-row"><b>${esc(t("lahn_rule"))}</b><span>${esc(t("expected"))}: <span class="ar">${esc(lahn.word)}</span></span>
      <span>${esc(t("heard"))}: ${esc(L(I18N.ar["k_" + lahn.kind], I18N.en["k_" + lahn.kind]) || lahn.kind)}</span></div>`);
    its.forEach((i) => rows.push(`<div class="fx-row"><b>${esc(L(i.rule_name_ar, i.rule_name_en))}</b>
      <span>${esc(t("expected"))}: ${esc(L(i.expected_ar, i.expected_en)) || t("none")}</span>
      <span>${esc(t("heard"))}: ${esc(L(i.recited_ar, i.recited_en)) || t("none")}</span>
      <span class="tip">${esc(L(i.tip_ar, i.tip_en))}</span></div>`));
    const you = w.t_start != null ? `<button class="play-mini" data-a="${w.t_start}" data-b="${w.t_end}">▶ ${esc(t("you"))} · ${digits(fmtTime(w.t_start))}</button>` : "";
    return `<article class="fx s-${sev}" data-word="${w.index}">
      <div class="fx-top"><span class="fx-word">${esc(w.text)}</span>
        ${err != null ? `<span class="fx-err" title="100 − GoP">${digits(err + "%")} ${esc(t("err_pct"))}</span>` : ""}
        <span class="badge s-${sev}">${esc(t("st_" + sev))}</span></div>
      ${rows.join("")}
      <div class="fx-actions">${you}${refButton(w.index)}</div></article>`;
  }).join("");
  bindPlayButtons(box);
}
function bindPlayButtons(root) {
  $$(".play-mini[data-a]", root).forEach((b) => b.addEventListener("click", (e) => {
    e.stopPropagation(); const a = Number(b.dataset.a), z = Number(b.dataset.b); S.sel = [a, z]; play(a, z);
  }));
  $$(".ref-btn[data-w]", root).forEach((b) => b.addEventListener("click", (e) => { e.stopPropagation(); playRef(Number(b.dataset.w)); }));
}

// ------------------------------------------------------------------ expert reciter replay (real recordings)
function refWord(i) { return S.ref && S.ref.words ? S.ref.words.find((w) => w.index === i) : null; }
function refButton(i) {
  if (!S.ref) return `<button class="play-mini ref-btn" disabled>${esc(t("ref_loading"))}</button>`;
  const w = refWord(i);
  if (!S.ref.available || !w) return `<span class="muted small">${esc(t("ref_none"))}</span>`;
  if (w.blocked) return `<span class="muted small">${esc(t("ref_blocked"))}</span>`;
  if (w.t_start == null) return `<span class="muted small">${esc(t("ref_none"))}</span>`;
  return `<button class="play-mini ref-btn" data-w="${i}">▶ ${esc(t("reciter_btn"))}</button>`;
}
function renderRefStatus() {
  const el = $("#refStatus"); if (!el) return;
  if (!S.ref) { el.textContent = S.result ? t("ref_loading") : ""; return; }
  const rc = S.ref.reciter, notice = L(S.ref.notice_ar, S.ref.notice_en);
  el.textContent = (S.ref.available && rc ? t("ref_ready", { n: L(rc.name_ar, rc.name_en) }) : "") + (notice ? (S.ref.available ? " — " : "") + notice : "");
}
async function loadReference(r) {
  if (!r || r.status !== "ok" || !r.reading_used || r.ayah_mismatch) { S.ref = { available: false, words: [] }; renderInlineFix(); renderTable(); return; }
  const key = `${r.reading_used}:${r.reading_sura}:${r.reading_aya}`;
  S.ref = null; renderRefStatus();
  try {
    const d = await api(`/api/reference?reading=${r.reading_used}&sura=${r.reading_sura}&aya=${r.reading_aya}`);
    if (S.result !== r) return;                         // a newer analysis replaced this one
    S.ref = d;
    if (d.available && d.audio && S.refKey !== key) {
      S.refBuf = null; S.refKey = key;
      try { const res = await fetch(d.audio); S.refBuf = await ctx().decodeAudioData(await res.arrayBuffer()); }
      catch (e) { S.ref = { ...d, available: false, notice_en: "Reciter audio could not be loaded.", notice_ar: "تعذّر تحميل صوت القارئ." }; }
    }
  } catch (e) { S.ref = { available: false, words: [], notice_en: e.message, notice_ar: e.message }; }
  if (S.result === r) { renderInlineFix(); renderTable(); }
}
function playRef(i) {
  const w = refWord(i); if (!w || !S.refBuf || w.t_start == null) return;
  stopPlayback();
  const c = ctx(); if (c.state === "suspended") c.resume();
  const src = c.createBufferSource(); src.buffer = S.refBuf; src.connect(c.destination);
  const a = Math.max(0, w.t_start - 0.12), z = Math.min(S.refBuf.duration, w.t_end + 0.18);
  src.start(0, a, z - a);
  S.player = { src, t0: c.currentTime, start: a, end: z, ref: true };
  src.onended = () => { if (S.player && S.player.src === src) S.player = null; };
}

// ------------------------------------------------------------------ sessions & dashboard (this browser only)
function saveSession(r) {
  if (!r || r.status !== "ok") return;
  const m = r.metrics || {};
  S.sessions.unshift({ ts: Date.now(), sura: r.sura, aya: r.aya, reading: r.reading_used, requested: r.requested_reading,
    acc: m.overall_accuracy ?? null, taj: m.tajweed_compliance ?? null, issues: (r.words || []).filter((w) => (w.severity || 0) >= 3).length,
    red: m.items_needs_correction || 0, mismatch: !!r.ayah_mismatch, policy: (r.gate && r.gate.policy) || S.policy,
    strict: !!(r.gate && r.gate.strict_active), ms: (r.timings_ms || {}).total_ms || null, dur: r.audio_duration_s || null });
  S.sessions = S.sessions.slice(0, MAX_SESSIONS);
  try { localStorage.setItem("q.sessions", JSON.stringify(S.sessions)); } catch (e) { /* storage full: keep in memory */ }
}
const avg = (xs) => { const v = xs.filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
const median = (xs) => { const v = xs.filter((x) => x != null).sort((a, b) => a - b); return v.length ? v[Math.floor((v.length - 1) / 2)] : null; };
function renderDashboard() {
  if (!$("#kSessions")) return;
  const ss = S.sessions, ok = ss.filter((x) => !x.mismatch);
  const week = ss.filter((x) => Date.now() - x.ts < 7 * 864e5).length;
  $("#kSessions").textContent = digits(ss.length); $("#kSessionsSub").textContent = digits(t("last7", { n: week }));
  const a = avg(ok.map((x) => x.acc)), tj = avg(ok.map((x) => x.taj)), md = median(ss.map((x) => x.ms));
  $("#kAccuracy").textContent = a == null ? t("none") : digits(Math.round(a) + "%");
  $("#kTajweed").textContent = tj == null ? t("none") : digits(Math.round(tj) + "%");
  $("#kLatency").textContent = md == null ? t("none") : digits((md / 1000).toFixed(1)) + " " + t("seconds");
  const w = S.health && S.health.engine && S.health.engine.warmup_ms;
  $("#kLatencySub").textContent = S.health ? `${S.health.engine.device || "cpu"}${w ? " · warm-up " + digits((w / 1000).toFixed(1)) + " " + t("seconds") : ""}` : "";
  $("#breakdown").innerHTML = S.readings.map((rd) => {
    const mine = ok.filter((x) => x.reading === rd.name), v = avg(mine.map((x) => x.acc));
    const label = `${rname(rd.name)}: ${v == null ? t("none") : Math.round(v) + "%"} · ${t("sessions_n", { n: mine.length })}`;
    return `<div class="bd-row" title="${esc(label)}"><span class="bd-name">${esc(rname(rd.name))}</span>
      <div class="bd-track"><div class="bd-bar" style="width:${v == null ? 0 : Math.max(1, v)}%"></div></div>
      <span class="bd-val">${v == null ? t("none") : digits(Math.round(v) + "%")}</span>
      <span class="bd-n">${digits(t("sessions_n", { n: mine.length }))}</span></div>`;
  }).join("");
  $("#gateList").innerHTML = S.readings.map((rd) => {
    const g = rd.gate || {};
    const m = g.metrics || {};
    const facts = g.status === "unverified" ? "" : [m.n_speakers != null ? `${digits(m.n_speakers)} ${S.lang === "ar" ? "قارئًا" : "speakers"}` : "",
      m.red_precision != null ? `${S.lang === "ar" ? "دقة الأحمر" : "red precision"} ${digits(Math.round(m.red_precision * 100) + "%")}` : "",
      m.false_red_rate_hi != null ? `${S.lang === "ar" ? "إنذار خاطئ ≤" : "false red ≤"} ${digits((m.false_red_rate_hi * 100).toFixed(1) + "%")}` : ""].filter(Boolean).join(" · ");
    return `<div class="gate-row"><div class="gate-top"><b>${esc(rname(rd.name))}</b>${gateBadge(g)}</div>
      ${facts ? `<div class="muted small">${esc(facts)}</div>` : ""}
      ${(g.reasons || []).length ? `<details><summary class="small">${esc(t("gate_reasons"))}</summary><ul class="small">${g.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>` : ""}</div>`;
  }).join("");
  const fmtD = (ts) => new Date(ts).toLocaleString(S.lang === "ar" ? "ar" : "en", { dateStyle: "short", timeStyle: "short" });
  $("#histBody").innerHTML = ss.slice(0, 25).map((x) => {
    const sname = S.surahs[x.sura - 1] ? L(S.surahs[x.sura - 1].name_ar, S.surahs[x.sura - 1].name_en) : x.sura;
    return `<tr><td>${esc(fmtD(x.ts))}</td><td>${esc(sname)} ${digits(x.sura + ":" + x.aya)}</td><td>${esc(rname(x.reading))}</td>
      <td>${x.mismatch ? `<span class="badge s-needs_correction">${esc(t("mismatch_short"))}</span>` : x.acc == null ? t("none") : digits(Math.round(x.acc) + "%")}</td>
      <td>${x.taj == null ? t("none") : digits(Math.round(x.taj) + "%")}</td><td>${digits(x.issues)}</td>
      <td>${esc(t(x.policy === "strict" ? "policy_strict" : "policy_practice").split(":")[0])}</td>
      <td>${x.ms ? digits((x.ms / 1000).toFixed(1)) + " " + t("seconds") : t("none")}</td></tr>`;
  }).join("");
  $("#histEmpty").hidden = ss.length > 0;
}

// ------------------------------------------------------------------ phones on the local network
async function openPhone() {
  const dlg = $("#phoneDlg"), body = $("#phoneBody");
  body.innerHTML = `<div class="spinner"></div>`;
  if (dlg.showModal) dlg.showModal(); else dlg.setAttribute("open", "");
  let d;
  try { d = await api("/api/lan"); } catch (e) { body.innerHTML = `<div class="banner error">${esc(e.message)}</div>`; return; }
  const here = location.hostname !== "localhost" && location.hostname !== "127.0.0.1" ? `<p class="small">${esc(t("phone_here", { u: location.origin }))}</p>` : "";
  const urls = d.urls || [];
  body.innerHTML = here + (urls.length ? `<p class="small">${esc(t("phone_scan"))}</p>` + urls.map((u) => `<div class="lan">
      ${u.qr_svg ? `<div class="qr">${u.qr_svg}</div>` : ""}
      <div class="lan-links">${u.https ? `<a href="${esc(u.https)}">${esc(u.https)}</a>` : ""}<a href="${esc(u.http)}">${esc(u.http)}</a></div></div>`).join("")
    : `<p class="small">${esc(L(d.hint_ar, d.hint_en))}</p>`) +
    `<p class="small muted">${esc(t(d.https_available ? "phone_https" : "phone_no_https"))}</p>`;
}
function renderMicHelp() {
  const el = $("#micHelp"); if (!el) return;
  const insecure = !window.isSecureContext || !navigator.mediaDevices;
  el.hidden = !insecure; if (insecure) el.textContent = t("mic_insecure");
  $("#recBtn").disabled = insecure;
}

function renderBanners(r) {
  const box = $("#resultBanners"); box.innerHTML = "";
  const add = (cls, html) => { const d = document.createElement("div"); d.className = `banner ${cls}`; d.innerHTML = html; box.appendChild(d); };
  if (r.status === "rerecord") {
    const msgs = (S.lang === "ar" ? r.preflight?.messages_ar : r.preflight?.messages_en) || [];
    const reasons = (r.rerecord_reasons || []).map((x) => x.message_ar || x.reason || x);
    const list = [...msgs, ...(S.lang === "ar" ? reasons.filter((x) => typeof x === "string") : [])];
    add("error", `<b>${esc(t("rerecord"))}</b>${list.length ? "<ul>" + list.map((m) => `<li>${esc(m)}</li>`).join("") + "</ul>" : ""}`);
  }
  if (r.ayah_mismatch) add("error", esc(t("mismatch")));
  if (r.backend === "synthetic") add("warn", esc(t("demo_banner")));
  const ri = r.reading_info || {};
  if (ri.maturity === "uncalibrated_drill_only") add("info", esc(t("drill", { r: rname(ri.name) })));
  else if (ri.name === "hafs_shatibiyya" && (r.notes || []).some((n) => n.startsWith("no Hafs judge"))) add("info", esc(t("hafs_uncal")));
}

function setRing(id, v, sub) {
  const el = $(id), ring = $(".ring", el), val = $(".val", ring), n = $(".num", ring);
  ring.classList.remove("good", "mid", "bad");
  if (v === null || v === undefined) { val.style.strokeDasharray = "0 100"; n.textContent = t("none"); }
  else {
    val.style.strokeDasharray = `${Math.max(0, Math.min(100, v))} 100`;
    n.textContent = digits(`${Math.round(v)}%`);
    ring.classList.add(v >= 85 ? "good" : v >= 60 ? "mid" : "bad");
  }
  if (sub !== undefined) $(id + "-sub").textContent = sub;
}
function renderMetrics(r) {
  const m = r.metrics || {}, d = m.definitions || {};
  setRing("#m-accuracy", m.overall_accuracy); setRing("#m-tajweed", m.tajweed_compliance); setRing("#m-gop", m.gop_score);
  const used = rname(r.reading_used);
  setRing("#m-match", m.qiraah_match_confidence, m.qiraah_match_confidence == null ? (r.detection && !r.detection.distinguishable ? t("detect_none") : used) : used);
  $("#m-accuracy").title = d.overall_accuracy || ""; $("#m-tajweed").title = d.tajweed_compliance || "";
  $("#m-gop").title = d.gop_score || ""; $("#m-match").title = d.qiraah_match_confidence || "";
}

function renderDetection(r) {
  const box = $("#detectBody"), d = r.detection;
  if (!d) { box.innerHTML = `<p class="det-note">${esc(t("detect_none"))}</p>`; return; }
  const rows = Object.entries(d.posterior).sort((a, b) => b[1] - a[1]);
  let html = rows.map(([k, p]) => `<div class="det-row ${k === r.reading_used ? "best" : ""}"><span class="name">${esc(rname(k))}</span>
    <div class="bar"><div style="width:${(d.distinguishable ? p : 0) * 100}%"></div></div><span class="pct">${d.distinguishable ? digits(Math.round(p * 100) + "%") : t("none")}</span></div>`).join("");
  let note = "";
  if (!d.distinguishable) note = t("identical");
  else {
    const same = Object.entries(d.posterior).filter(([k, p]) => k !== d.detected && Math.abs(p - d.posterior[d.detected]) < 1e-6).map(([k]) => k);
    if (same.length) note = t("same_as", { a: rname(d.detected), b: same.map(rname).join(S.lang === "ar" ? " و" : " and ") });
    if (r.requested_reading !== "auto" && d.detected !== r.reading_used && d.posterior[d.detected] >= 0.9 && !same.includes(r.reading_used))
      note = (note ? note + " " : "") + t("sounds_like", { r: rname(d.detected) });
  }
  if (note) html += `<p class="det-note">${esc(note)}</p>`;
  if (d.points && d.points.length) {
    html += `<div class="points">` + d.points.slice(0, 6).map((p) => {
      const pos = p.dll >= 0, who = pos ? p.best_readings : p.other_readings;
      return `<div class="point"><span class="ph">${esc(p.best)}</span><span class="vs">↔</span><span class="ph">${esc(p.other)}</span>
        <span class="dll ${pos ? "pos" : "neg"}" title="Δ log-likelihood">${pos ? "+" : ""}${digits(p.dll.toFixed(1))} · ${esc(t("favours", { r: who.map(rname).join(" / ") }))}</span></div>`;
    }).join("") + `</div>`;
  }
  box.innerHTML = html;
}

function renderSummary(r) {
  const items = r.items || [], c = (s) => items.filter((i) => i.state === s).length;
  const rows = [["needs_correction", c("needs_correction")], ["likely_needs_correction", c("likely_needs_correction")],
    ["correct", c("correct") + c("likely_correct")], ["uncertain", c("uncertain")], ["lahn", (r.integrity || []).length], ["not_assessed", c("not_assessed")]];
  $("#summaryBody").innerHTML = rows.map(([s, n]) => `<div class="sum s-${s}"><span>${esc(t("st_" + s))}</span><b>${digits(n)}</b></div>`).join("");
}

function renderHighlighted(r) {
  const box = $("#ayahText"); box.innerHTML = "";
  (r.text || []).forEach((w) => {
    const meta = (r.words || [])[w.index] || {};
    const sp = document.createElement("span");
    sp.className = `w sev-${meta.severity || 0}` + (meta.integrity === "lahn_jali" ? " lahn" : "") + (meta.t_start != null ? " clickable" : "");
    sp.dataset.word = w.index;
    w.segments.forEach((sg) => {
      const s = document.createElement("span"); s.className = "seg" + (sg.state ? ` s-${sg.state}` : ""); s.textContent = sg.text;
      if (sg.items && sg.items.length) {
        const names = sg.items.map((i) => r.items[i]).filter(Boolean).map((i) => `${L(i.rule_name_ar, i.rule_name_en)}: ${t("st_" + i.state)}`);
        s.title = names.join("\n");
      }
      sp.appendChild(s);
    });
    const gop = meta.gop_score != null ? `GoP ${Math.round(meta.gop_score)}` : "";
    sp.title = sp.title || gop;
    sp.addEventListener("click", () => {
      if (meta.t_start != null) { S.sel = [meta.t_start, meta.t_end]; play(meta.t_start, meta.t_end); }
      const card = $(`#fixList .fx[data-word="${w.index}"]`);
      if (card) { card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash"); card.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
      const row = $(`#vtBody tr[data-word="${w.index}"]`);
      $$("#vtBody tr.sel").forEach((x) => x.classList.remove("sel"));
      if (row) { $$(`#vtBody tr[data-word="${w.index}"]`).forEach((x) => x.classList.add("sel")); row.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
    });
    box.appendChild(sp);
  });
  const n = document.createElement("span"); n.className = "ayah-num"; n.textContent = `﴿${String(r.reading_aya || r.aya).replace(/[0-9]/g, (d) => "٠١٢٣٤٥٦٧٨٩"[d])}﴾`;
  box.appendChild(n);
  $("#legend").hidden = false;
}

function renderTable() {
  const rows = visibleItems(), body = $("#vtBody");
  body.innerHTML = rows.map((it) => {
    const time = it.t_start != null ? `<button class="play-mini" data-a="${it.t_start}" data-b="${it.t_end}" title="${esc(t("replay"))}">▶ ${digits(fmtTime(it.t_start))}</button>` : t("none");
    const graded = it.lahn ? "" : `<span class="graded">${esc(t(it.graded ? "graded_yes" : "graded_no"))}</span>`;
    return `<tr data-word="${it.word_index}" data-idx="${it.index}">
      <td class="word">${esc(it.word)}</td>
      <td><div class="rule-name">${esc(L(it.rule_name_ar, it.rule_name_en))}</div><div class="rule-cat">${esc(L(it.category_ar, it.category_en))}${S.lang === "ar" ? "" : " · " + esc(it.rule_name_ar)}</div></td>
      <td>${esc(L(it.expected_ar, it.expected_en)) || t("none")}</td>
      <td>${esc(L(it.recited_ar, it.recited_en)) || t("none")}</td>
      <td class="time">${time}</td>
      <td class="time">${it.word_index != null && it.word_index >= 0 ? refButton(it.word_index) : t("none")}</td>
      <td><span class="badge s-${it.state}">${esc(t("st_" + it.state))}</span>${graded}</td>
      <td class="tip" title="${esc(L(it.desc_ar, it.desc_en))}">${esc(L(it.tip_ar, it.tip_en))}</td></tr>`;
  }).join("");
  $("#vtEmpty").hidden = rows.length > 0;
  $("#vtEmpty").textContent = S.filter === "issues" ? t("no_issues") : t("no_items");
  bindPlayButtons(body);
  $$("tr", body).forEach((tr) => tr.addEventListener("click", () => {
    $$("#vtBody tr.sel").forEach((x) => x.classList.remove("sel")); tr.classList.add("sel");
    const w = $(`#ayahText .w[data-word="${tr.dataset.word}"]`); if (w) { w.classList.remove("flash"); void w.offsetWidth; w.classList.add("flash"); }
  }));
}

function renderTech(r) {
  const tm = r.timings_ms || {}, pf = (r.preflight && r.preflight.metrics) || {};
  const parts = [
    `<div>${esc(t("t_reading"))}: <b>${esc(rname(r.reading_used || r.requested_reading))}</b> ${r.reading_sura ? `(${r.reading_sura}:${r.reading_aya})` : ""} · <code>${esc(r.profile || "")}</code></div>`,
    `<div>${esc(t("t_backend"))}: <code>${esc(r.backend)}</code> · ${esc(t("t_timing"))}: ${digits(((tm.total_ms || 0) / 1000).toFixed(1))} ${t("seconds")}</div>`,
    `<div>${esc(t("t_audio"))}: ${esc(t("t_dur"))} ${digits(num(pf.duration_s, 1) ?? "—")} ${t("seconds")} · ${esc(t("t_snr"))} ${digits(num(pf.snr_db, 0) ?? "—")} dB</div>`,
  ];
  const notes = r.notes || [];
  if (notes.length) parts.push(`<div>${esc(t("t_notes"))}:<ul>${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div>`);
  $("#techBody").innerHTML = parts.join("");
}

// ------------------------------------------------------------------ ahkam reference
async function loadRules() {
  const reading = $("#rulesReadingSel").value || "auto";
  let data = S.rulesCache[reading];
  try { if (!data) data = S.rulesCache[reading] = await api(`/api/rules?reading=${reading}`); }
  catch (e) { $("#rulesBody").innerHTML = `<div class="banner error">${esc(e.message)}</div>`; return; }
  const byCat = {};
  data.rules.forEach((r) => (byCat[r.category] ||= []).push(r));
  $("#rulesBody").innerHTML = data.categories.filter((c) => byCat[c.key]).map((c) => `<div class="cat"><h3>${esc(L(c.name_ar, c.name_en))}</h3><div class="rules-grid">` +
    byCat[c.key].map((r) => `<div class="rule-card"><div class="rn">${esc(L(r.name_ar, r.name_en))}${r.rule.includes(".") ? `<span class="tag">${esc(rname(r.rule.startsWith("warsh.") ? "warsh_azraq" : "shuba_shatibiyya"))}</span>` : ""}</div>
      <div class="ro">${esc(S.lang === "ar" ? r.name_en : r.name_ar)}</div><p>${esc(L(r.desc_ar, r.desc_en))}</p><p class="rt">${esc(L(r.tip_ar, r.tip_en))}</p></div>`).join("") + `</div></div>`).join("");
  const rs = S.readings.map((x) => x.name);
  $("#maddTable").innerHTML = `<thead><tr><th>${esc(t("c_rule"))}</th>${rs.map((x) => `<th>${esc(rname(x))}</th>`).join("")}</tr></thead><tbody>` +
    data.madd_matrix.map((m) => `<tr><td><div class="rule-name">${esc(L(m.name_ar, m.name_en))}</div></td>${rs.map((x) => `<td>${m[x] && m[x].length ? digits(m[x].join(" / ")) : t("none")}</td>`).join("")}</tr>`).join("") + `</tbody>`;
}

// ------------------------------------------------------------------ wiring
function bind() {
  $("#langBtn").addEventListener("click", () => { S.lang = S.lang === "ar" ? "en" : "ar"; localStorage.setItem("q.lang", S.lang); applyLang(); });
  $("#themeBtn").addEventListener("click", () => { S.theme = S.theme === "dark" ? "light" : "dark"; localStorage.setItem("q.theme", S.theme); applyTheme(); });
  $$(".tab").forEach((b) => b.addEventListener("click", () => {
    $$(".tab").forEach((x) => { x.classList.toggle("active", x === b); x.setAttribute("aria-selected", x === b); });
    $$(".view").forEach((v) => (v.hidden = v.id !== `view-${b.dataset.view}`));
    if (b.dataset.view === "rules") loadRules(); else if (b.dataset.view === "dashboard") refreshDashboard(); else drawWave();
  }));
  $("#readingSel").addEventListener("change", onReadingChange);
  $("#surahSel").addEventListener("change", () => { fillAyat(1); clearResult(); loadAyah(); });
  $("#ayahSel").addEventListener("change", () => { clearResult(); loadAyah(); });
  $("#rulesReadingSel").addEventListener("change", loadRules);
  $("#recBtn").addEventListener("click", toggleRecord);
  $("#fileInp").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) setAudio(f, f.name).then(() => S.audio.buffer && toast(t("file_loaded"))); e.target.value = ""; });
  $("#playBtn").addEventListener("click", () => (S.player ? stopPlayback() : (S.sel = null, play(0))));
  $("#analyzeBtn").addEventListener("click", analyze);
  $("#policySel").addEventListener("change", () => { S.policy = $("#policySel").value; localStorage.setItem("q.policy", S.policy); clearResult(); });
  $("#phoneBtn").addEventListener("click", openPhone);
  $("#phoneClose").addEventListener("click", () => $("#phoneDlg").close());
  $("#clearHist").addEventListener("click", () => {
    if (!confirm(S.lang === "ar" ? "مسح سجل الجلسات من هذا المتصفح؟" : "Clear the session history in this browser?")) return;
    S.sessions = []; localStorage.removeItem("q.sessions"); renderDashboard();
  });
  $$(".seg-btn").forEach((b) => b.addEventListener("click", () => {
    S.filter = b.dataset.filter; $$(".seg-btn").forEach((x) => x.classList.toggle("active", x === b)); renderTable(); drawWave();
  }));
  const dz = $("#dropZone");
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setAudio(f, f.name); });
  dz.addEventListener("click", (e) => {
    if (!S.audio.buffer) { $("#fileInp").click(); return; }
    const r = dz.getBoundingClientRect(), x = (e.clientX - r.left) / r.width;
    S.sel = null; play(x * S.audio.buffer.duration);
  });
  dz.addEventListener("keydown", (e) => { if ((e.key === " " || e.key === "Enter") && S.audio.buffer) { e.preventDefault(); S.player ? stopPlayback() : play(0); } });
  window.addEventListener("resize", () => drawWave());
}

async function refreshDashboard() {
  try { const rd = await api("/api/readings"); S.readings = rd.readings; } catch (e) { /* keep the last copy */ }
  renderDashboard();
}

async function init() {
  document.documentElement.dataset.theme = S.theme;
  bind();
  pollHealth();
  try {
    const [rd, sr] = await Promise.all([api("/api/readings"), api("/api/surahs")]);
    S.readings = rd.readings; S.surahs = sr.surahs;
  } catch (e) { showError(e.message); return; }
  applyLang();
  await loadAyah();
}
document.addEventListener("DOMContentLoaded", init);
