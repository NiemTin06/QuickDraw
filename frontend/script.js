
const canvas = document.getElementById("drawingCanvas");
const ctx = canvas.getContext("2d");
const clearBtn = document.getElementById("clearBtn");
const confidence = document.getElementById("confidence");
const confidenceBar = document.getElementById("confidenceBar");
const container = document.querySelector(".container");
const getModelInfo= document.querySelector(".get-info")
const predictBtn = document.getElementById("predictBtn");
const prediction = document.getElementById("prediction");
const topPredictions = document.getElementById("topPredictions");
const canvasWrapper = document.querySelector(".canvas-wrapper");
const handCanvas = document.getElementById("handCanvas");
const handCtx = handCanvas.getContext("2d");
const video = document.getElementById("cameraVideo");
const toggleCameraBtn = document.getElementById("toggleCameraBtn");
const fingerCursor = document.getElementById("fingerCursor");

let isCameraMode = false;
let camera = null;
let prevX = null;
let prevY = null;
let isDrawing = false;
let hasDrawing = false;

function setupBrush() {
    ctx.lineWidth = 8;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#000000";
}

function resizeCanvases(w, h) {
    canvas.width = w;
    canvas.height = h;
    handCanvas.width = w;
    handCanvas.height = h;
    setupBrush(); // Cài lại độ dày & màu nét vẽ sau khi resize
    hasDrawing = false;
}

resizeCanvases(512, 512);

function getPosition(event) {
    const rect = canvas.getBoundingClientRect();

    return {
        x: (event.clientX - rect.left) * canvas.width / rect.width,
        y: (event.clientY - rect.top) * canvas.height / rect.height
    };
}
function stopDrawing() {
    isDrawing = false;
    ctx.closePath();
}

canvas.addEventListener("pointerdown", (event) => {
    isDrawing = true;
    hasDrawing = true;

    const position = getPosition(event);

    ctx.beginPath();
    ctx.moveTo(position.x, position.y);

    canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
    if (!isDrawing) return;

    const position = getPosition(event);

    ctx.lineTo(position.x, position.y);
    ctx.stroke();
});
canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

clearBtn.addEventListener("click", () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    hasDrawing = false;
    prediction.textContent = "";
    confidence.textContent = "0%";
    confidenceBar.style.width = "0%";
    topPredictions.innerHTML = "";
});
predictBtn.addEventListener("click", async () => {
    if (!hasDrawing) {
        alert("Please draw something first!");
        return;
    }

    try {
        prediction.textContent = "Predicting...";
        confidence.textContent = "0%";
        confidenceBar.style.width = "0%";

        const blob = await new Promise((resolve) => {
            canvas.toBlob(resolve, "image/png");
        });

        const formData = new FormData();
        formData.append("file", blob, "drawing.png");
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            body: formData
        });
        if (!response.ok) {
            throw new Error("API request failed");
        }
        const data = await response.json();

        // Hiển thị nhãn dự đoán
        prediction.textContent = data.prediction;

        // Hiển thị confidence
        const percent = data.confidence * 100;

        confidence.textContent = percent.toFixed(2) + "%";
        confidenceBar.style.width = percent + "%";

        // Hiển thị Top 3
        topPredictions.innerHTML = "";

        data.top_predictions.forEach((item, index) => {
            const percent = item.confidence * 100;

            const div = document.createElement("div");

            div.innerHTML = `
                <p>
                    ${index + 1}. ${item.label}
                    - ${percent.toFixed(2)}%
                </p>
                <div class="prediction-bar">
                    <div style="width: ${percent}%"></div>
                </div>
            `;

            topPredictions.appendChild(div);
        });

    } catch (error) {
        console.error(error);
        prediction.textContent = "Prediction failed";
        alert(error.message);
    }
});

const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
});

hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.7
});

let likeStartTime = null;
let likeTriggered = false;
let clearStartTime = null;
let clearTriggered = false;
const CLEAR_HOLD_MS = 800;
const LIKE_HOLD_MS = 700;

function getDistance(p1, p2) {
    return Math.hypot(p1.x - p2.x, p1.y - p2.y);
}
function isThumbsUp(landmarks) {
    const wrist = landmarks[0];
    const thumbTip = landmarks[4];
    const thumbIp = landmarks[3];
    const thumbMcp = landmarks[2];
    const indexMcp = landmarks[5];

    // 1. Ngón cái giơ thẳng lên trên và cao hơn gốc ngón trỏ
    const isThumbUp =
        thumbTip.y < thumbIp.y &&
        thumbIp.y < thumbMcp.y &&
        thumbTip.y < indexMcp.y;

    // 2. Bốn ngón còn lại đều gập (đầu ngón gần cổ tay hơn khớp giữa)
    const isIndexFolded = getDistance(landmarks[8], wrist) < getDistance(landmarks[6], wrist);
    const isMiddleFolded = getDistance(landmarks[12], wrist) < getDistance(landmarks[10], wrist);
    const isRingFolded = getDistance(landmarks[16], wrist) < getDistance(landmarks[14], wrist);
    const isPinkyFolded = getDistance(landmarks[20], wrist) < getDistance(landmarks[18], wrist);

    return isThumbUp && isIndexFolded && isMiddleFolded && isRingFolded && isPinkyFolded;
}
function isOpenPalm(landmarks) {
    const wrist = landmarks[0];

    // 4 ngón (trỏ, giữa, áp út, út) duỗi thẳng: đầu ngón xa cổ tay hơn khớp giữa
    const isIndexOpen = getDistance(landmarks[8], wrist) > getDistance(landmarks[6], wrist);
    const isMiddleOpen = getDistance(landmarks[12], wrist) > getDistance(landmarks[10], wrist);
    const isRingOpen = getDistance(landmarks[16], wrist) > getDistance(landmarks[14], wrist);
    const isPinkyOpen = getDistance(landmarks[20], wrist) > getDistance(landmarks[18], wrist);

    // Ngón cái duỗi ra: đầu ngón cái xa gốc ngón út (17) hơn khớp ngón cái (3)
    const isThumbOpen = getDistance(landmarks[4], landmarks[17]) > getDistance(landmarks[3], landmarks[17]);

    return isThumbOpen && isIndexOpen && isMiddleOpen && isRingOpen && isPinkyOpen;
}

hands.onResults((results) => {
    if (!isCameraMode) return;
    handCtx.clearRect(0, 0, handCanvas.width, handCanvas.height);
    if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) {
        fingerCursor.style.display = "none";
        prevX = null;
        prevY = null;
        likeStartTime = null;
        likeTriggered = false;
        clearStartTime = null;
        clearTriggered = false;
        return;
    }
    const landmarks = results.multiHandLandmarks[0];
    drawConnectors(handCtx, landmarks, HAND_CONNECTIONS, {
        color: "#22c55e",
        lineWidth: 3
    });
    drawLandmarks(handCtx, landmarks, {
        color: "#ef4444",
        lineWidth: 1,
        radius: 4
    });

    const indexTip = landmarks[8];
    const indexPip = landmarks[6];
    const middleTip = landmarks[12];
    const middlePip = landmarks[10];
    const x = (1 - indexTip.x) * canvas.width;
    const y = indexTip.y * canvas.height;
    const isIndexUp = indexTip.y < indexPip.y;
    const isMiddleDown = middleTip.y > middlePip.y;

    fingerCursor.style.display = "block";
    fingerCursor.style.left = `${(1 - indexTip.x) * 100}%`;
    fingerCursor.style.top = `${indexTip.y * 100}%`;

    if (isThumbsUp(landmarks)) {
        prevX = null;
        prevY = null;
        clearStartTime = null;
        clearTriggered = false;

        if (!likeStartTime) likeStartTime = Date.now();
        fingerCursor.style.background = likeTriggered ? "#3b82f6" : "#f59e0b";

        if (!likeTriggered && hasDrawing && Date.now() - likeStartTime >= LIKE_HOLD_MS) {
            likeTriggered = true;
            predictBtn.click();
        }
        return;
    }
    if (isOpenPalm(landmarks)) {
        prevX = null;
        prevY = null;
        likeStartTime = null;
        likeTriggered = false;

        if (!clearStartTime) clearStartTime = Date.now();
        fingerCursor.style.background = "#a855f7";

        if (!clearTriggered && hasDrawing && Date.now() - clearStartTime >= CLEAR_HOLD_MS) {
            clearTriggered = true;
            clearBtn.click();
        }
        return;
    }

    likeStartTime = null;
    likeTriggered = false;
    clearStartTime = null;
    clearTriggered = false;

    if (isIndexUp && isMiddleDown) {
        fingerCursor.style.background = "#22c55e";
        hasDrawing = true;

        if (prevX !== null && prevY !== null) {
            ctx.beginPath();
            ctx.moveTo(prevX, prevY);
            ctx.lineTo(x, y);
            ctx.stroke();
        }
        prevX = x;
        prevY = y;
    }
    else {
        fingerCursor.style.background = "#ef4444";
        prevX = null;
        prevY = null;
    }
});

toggleCameraBtn.addEventListener("click", async () => {
    if (!isCameraMode) {
        isCameraMode = true;
        container.classList.add("camera-active");
        canvasWrapper.classList.add("camera-active");
        resizeCanvases(1920,1080); // Phóng to khung vẽ khi dùng tay
        video.style.display = "block";
        toggleCameraBtn.textContent = "Tắt Camera Mode";
        if (!camera) {
            camera = new Camera(video, {
                onFrame: async () => {
                    if (isCameraMode) {
                        await hands.send({ image: video });
                    }
                },
                width: 800,
                height: 600
            });
        }
        await camera.start();
    }
    else {
        isCameraMode = false;
        container.classList.remove("camera-active");
        canvasWrapper.classList.remove("camera-active");
        resizeCanvases(512, 512); // Trả về 512x512 khi vẽ chuột

        video.style.display = "none";
        fingerCursor.style.display = "none";
        handCtx.clearRect(0, 0, handCanvas.width, handCanvas.height);
        toggleCameraBtn.textContent = "Camera Mode";
        prevX = null;
        prevY = null;

        if (camera) {
            camera.stop();
        }
    }
});

const modelModal = document.getElementById("modelModal");
const closeModalBtn = document.getElementById("closeModalBtn");
let cachedModelInfo = null;

function renderModelInfo(data) {
    document.getElementById("infoModel").textContent = data.model;
    document.getElementById("infoFramework").textContent = data.framework;
    document.getElementById("infoInputShape").textContent = data.input_shape.join(" × ");
    document.getElementById("infoNumClasses").textContent = data.number_of_classes;
    const infoClasses = document.getElementById("infoClasses");
    infoClasses.innerHTML = data.classes
        .map((cls) => `<span class="class-tag">${cls}</span>`)
        .join("");
}
function closeModal() {
    modelModal.classList.remove("active");
}

getModelInfo.addEventListener("click", async () => {
    modelModal.classList.add("active");

    // Nếu đã tải rồi thì hiển thị luôn, không gọi lại API
    if (cachedModelInfo) {
        renderModelInfo(cachedModelInfo);
        return;
    }

    try {
        const response = await fetch("http://127.0.0.1:8000/model/info");
        if (!response.ok) {
            throw new Error("Không thể tải thông tin model");
        }
        cachedModelInfo = await response.json();
        renderModelInfo(cachedModelInfo);
    } catch (error) {
        console.error(error);
        document.getElementById("infoModel").textContent = "Failed to load";
        alert(error.message);
    }
});
closeModalBtn.addEventListener("click", closeModal);
modelModal.addEventListener("click", (e) => {
    if (e.target === modelModal) closeModal();
});
document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modelModal.classList.contains("active")) {
        closeModal();
    }
});