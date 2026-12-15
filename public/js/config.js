/**
 * API Base URL Configuration for DentalVision AI
 * - Locally (localhost / 127.0.0.1): uses same-origin ("")
 * - On Vercel: points to the Hugging Face Docker Space backend
 *
 * Replace HF_SPACE_URL after creating your Space:
 *   https://<your-hf-username>-dental-disease-detection.hf.space
 */
window.DENTAL_API_BASE = (
  window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
)
  ? ""
  : "https://AhmadBurhan676-dental-disease-detection.hf.space";
