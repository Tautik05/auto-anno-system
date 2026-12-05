const form = document.getElementById("gen-form");
const submitBtn = document.getElementById("submit-btn");
const progressWrap = document.getElementById("progress-wrap");
const progressFill = document.getElementById("progress-fill");
const statusText = document.getElementById("status-text");
const errorBox = document.getElementById("error-box");
const placeholder = document.getElementById("placeholder");
const resultArea = document.getElementById("result-area");
const videoPlayer = document.getElementById("video-player");
const downloadLink = document.getElementById("download-link");

let pollTimer = null;

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.style.display = "block";
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (pollTimer) clearInterval(pollTimer);

  const slideFile = document.getElementById("slide").files[0];
  const audioFile = document.getElementById("audio").files[0];
  if (!slideFile || !audioFile) {
    showError("Please select both a slide and an audio file.");
    return;
  }

  errorBox.style.display = "none";
  resultArea.style.display = "none";
  placeholder.style.display = "flex";
  progressWrap.style.display = "block";
  progressFill.style.width = "5%";
  statusText.textContent = "Uploading files...";
  submitBtn.disabled = true;

  try {
    const fd = new FormData(form);
    const res = await fetch("/api/generate", { method: "POST", body: fd });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || "Upload failed");
    }
    const { job_id } = await res.json();

    pollTimer = setInterval(async () => {
      try {
        const jr = await fetch(`/api/jobs/${job_id}`);
        const job = await jr.json();
        progressFill.style.width = `${job.progress || 0}%`;
        statusText.textContent = job.message || job.status;

        if (job.status === "completed") {
          clearInterval(pollTimer);
          submitBtn.disabled = false;
          const r = job.result;
          placeholder.style.display = "none";
          resultArea.style.display = "block";
          videoPlayer.src = `${r.video_url}?t=${Date.now()}`;
          downloadLink.href = r.video_url;
          document.getElementById("badge-res").textContent = r.resolution;
          document.getElementById("badge-dur").textContent = `${r.duration}s`;
          document.getElementById("badge-cnt").textContent = `${r.annotation_count} annotations`;

          const totalTime = r.timings?.total_s != null ? `${r.timings.total_s}s total` : "";
          const tokCount = r.token_usage?.total_tokens != null ? `${r.token_usage.total_tokens} tokens` : "";
          document.getElementById("badge-perf").textContent = [totalTime, tokCount].filter(Boolean).join(" · ");

          document.getElementById("transcript-pre").textContent = r.transcript;
          document.getElementById("plan-pre").textContent = JSON.stringify(r.plan, null, 2);
          document.getElementById("metrics-pre").textContent = JSON.stringify(
            { timings: r.timings, token_usage: r.token_usage },
            null,
            2
          );
        } else if (job.status === "failed") {
          clearInterval(pollTimer);
          submitBtn.disabled = false;
          showError(job.error || "Processing failed.");
        }
      } catch (err) {
        clearInterval(pollTimer);
        submitBtn.disabled = false;
        showError(err.message);
      }
    }, 1000);
  } catch (err) {
    submitBtn.disabled = false;
    showError(err.message);
  }
});
