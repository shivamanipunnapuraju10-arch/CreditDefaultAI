// ==========================================
// CreditRisk - Frontend JavaScript
// ==========================================

const API_BASE = "https://creditdefaultai.onrender.com";

// All 10 model features
const FEATURES = [
    "PAY_0",
    "PAY_2",
    "LIMIT_BAL",
    "PAY_4",
    "PAY_AMT1",
    "BILL_AMT1",
    "PAY_AMT2",
    "PAY_3",
    "BILL_AMT2",
    "PAY_AMT3"
];


// ==========================================
// 1. DASHBOARD STATISTICS
// ==========================================

async function loadDashboardStats() {
    try {
        const response = await fetch(`${API_BASE}/dashboard-stats`);

        if (!response.ok) {
            throw new Error("Dashboard data unavailable");
        }

        const data = await response.json();

        document.getElementById("totalPredictions").textContent =
            data.total_predictions;

        document.getElementById("potentialDefaults").textContent =
            data.potential_defaults;

        document.getElementById("noDefaults").textContent =
            data.no_defaults;

        document.getElementById("averageRisk").textContent =
            Number(data.average_probability).toFixed(2) + "%";

    } catch (error) {
        console.error("Dashboard error:", error);
    }
}


// ==========================================
// 2. PREDICTION FORM
// ==========================================

const predictionForm = document.getElementById("predictionForm");

predictionForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    const message = document.getElementById("message");
    const button = document.getElementById("predictButton");

    const customerName =
        document.getElementById("customer_name").value.trim() || "Guest";

    const email =
        document.getElementById("email").value.trim();

    // Prepare customer data
    const payload = {
        customer_name: customerName,
        email: email || null
    };

    // Collect all 10 financial features
    for (const feature of FEATURES) {

        const value = document.getElementById(feature).value;

        if (value === "") {
            message.textContent = `Please enter ${feature}.`;
            return;
        }

        payload[feature] = Number(value);

        if (!Number.isFinite(payload[feature])) {
            message.textContent = `Invalid value for ${feature}.`;
            return;
        }
    }

    try {

        button.disabled = true;
        button.textContent = "Analyzing...";
        message.textContent = "Analyzing customer credit risk...";

        const response = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Prediction failed. Please try again."
            );
        }

        // Display prediction result
        displayPredictionResult(data, customerName);

        message.textContent = "Prediction completed successfully.";

        // Automatically refresh dashboard and history
        await loadDashboardStats();
        await loadPredictionHistory();

    } catch (error) {

        console.error("Prediction error:", error);
        message.textContent = error.message;

    } finally {

        button.disabled = false;
        button.textContent = "Analyze Credit Risk →";
    }
});


// ==========================================
// 3. DISPLAY PREDICTION RESULT
// ==========================================

function displayPredictionResult(data, customerName) {

    const resultSection = document.getElementById("result");
    const resultDetails = document.getElementById("resultDetails");

    const probability = Number(data.default_probability).toFixed(2);

    const resultText = data.result || "Prediction Completed";

    const threshold = Number(data.threshold);

    const thresholdPercent = threshold <= 1
        ? (threshold * 100).toFixed(0)
        : threshold.toFixed(0);

    const resultClass = Number(data.prediction) === 1
        ? "potential-default"
        : "no-default";

    resultDetails.innerHTML = `
        <div class="result-details">

            <div class="result-item">
                <span>Customer Name</span>
                <h3>${escapeHTML(customerName)}</h3>
            </div>

            <div class="result-item">
                <span>Default Probability</span>
                <h3>${probability}%</h3>
            </div>

            <div class="result-item">
                <span>Prediction</span>
                <h3 class="${resultClass}">
                    ${escapeHTML(resultText)}
                </h3>
            </div>

            <div class="result-item">
                <span>Decision Threshold</span>
                <h3>${thresholdPercent}%</h3>
            </div>

            <div class="result-item">
                <span>Machine Learning Model</span>
                <h3>${escapeHTML(data.model || "Random Forest")}</h3>
            </div>

            <div class="result-item">
                <span>Database Status</span>
                <h3>${escapeHTML(data.database_status || "Saved")}</h3>
            </div>

        </div>
    `;

    resultSection.style.display = "block";

    resultSection.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });
}


// ==========================================
// 4. PREDICTION HISTORY
// ==========================================

async function loadPredictionHistory() {

    const historyBody = document.getElementById("historyBody");

    try {

        historyBody.innerHTML = `
            <tr>
                <td colspan="6">Loading prediction history...</td>
            </tr>
        `;

        const response = await fetch(`${API_BASE}/prediction-history`);

        if (!response.ok) {
            throw new Error("Unable to load prediction history");
        }

        const records = await response.json();

        historyBody.innerHTML = "";

        if (!Array.isArray(records) || records.length === 0) {

            historyBody.innerHTML = `
                <tr>
                    <td colspan="6">No prediction records found.</td>
                </tr>
            `;

            return;
        }

        records.forEach(record => {

            const row = document.createElement("tr");

            const values = [
                record.prediction_id,
                record.customer_name,
                `${Number(record.default_probability).toFixed(2)}%`,
                record.result,
                record.model,
                formatDate(record.predicted_at)
            ];

            values.forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value ?? "-";

                row.appendChild(cell);
            });

            historyBody.appendChild(row);
        });

    } catch (error) {

        console.error("History error:", error);

        historyBody.innerHTML = `
            <tr>
                <td colspan="6">Unable to load prediction history.</td>
            </tr>
        `;
    }
}


// ==========================================
// 5. REFRESH HISTORY BUTTON
// ==========================================

document.getElementById("historyButton").addEventListener(
    "click",
    loadPredictionHistory
);


// ==========================================
// 6. DATE FORMAT
// ==========================================

function formatDate(dateValue) {

    if (!dateValue) {
        return "-";
    }

    const date = new Date(dateValue);

    if (isNaN(date.getTime())) {
        return dateValue;
    }

    return date.toLocaleString("en-IN");
}


// ==========================================
// 7. HTML SAFETY
// ==========================================

function escapeHTML(value) {

    return String(value ?? "").replace(/[&<>"']/g, function (character) {

        const entities = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#039;"
        };

        return entities[character];
    });
}


// ==========================================
// 8. LOAD DATA WHEN WEBSITE OPENS
// ==========================================

document.addEventListener("DOMContentLoaded", function () {

    loadDashboardStats();

    loadPredictionHistory();

});