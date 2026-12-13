async function RunSentimentAnalysis() {
    const textToAnalyze = document.getElementById("textToAnalyze").value.trim();
    const result = document.getElementById("system_response");

    result.textContent = "Analyzing...";
    try {
        const query = new URLSearchParams({ textToAnalyze });
        const response = await fetch(`/emotionDetector?${query}`);
        const message = await response.text();
        result.textContent = message;
        if (!response.ok) {
            result.setAttribute("role", "alert");
        } else {
            result.removeAttribute("role");
        }
    } catch (error) {
        result.textContent = "Unable to contact the application. Please try again.";
        result.setAttribute("role", "alert");
    }
}
