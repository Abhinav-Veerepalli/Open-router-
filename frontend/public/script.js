document.addEventListener("DOMContentLoaded", () => {
    // 🔷 Typing effect
    const element = document.getElementById("typing-text");
    if (element) {
        const text = element.innerText;
        element.innerText = "";

        let i = 0;

        function type() {
            if (i < text.length) {
                element.innerText += text.charAt(i);
                i++;
                setTimeout(type, 10);
            }
        }

        type();
    }

    // 🔷 Load history
    loadHistory();
});

// 🔥 Keep this OUTSIDE (global)
async function loadHistory() {
    const res = await fetch('/history');
    const data = await res.json();

    const simple = document.getElementById('simple');
    const medium = document.getElementById('medium');
    const complex = document.getElementById('complex');

    if (!simple || !medium || !complex) return;

    simple.innerHTML = '';
    medium.innerHTML = '';
    complex.innerHTML = '';

    data.reverse().forEach(item => {
        const el = document.createElement('div');
        el.className = 'history-item';

        // trim long text
        el.innerText = item.prompt.slice(0, 40) + "...";

        // click to reuse prompt
        el.onclick = () => {
            document.querySelector('input[name="prompt"]').value = item.prompt;
        };

        if (item.model === 'cheap_model') {
            simple.appendChild(el);
        } else if (item.model === 'mid_model') {
            medium.appendChild(el);
        } else {
            complex.appendChild(el);
        }
    });
}

// 🔥 MUST be global for onclick
function toggle(id) {
    const el = document.getElementById(id);
    if (!el) return;

    el.style.display = el.style.display === 'none' ? 'block' : 'none';

    // highlight active button
    document.querySelectorAll('.btn').forEach(btn => btn.classList.remove('active'));

    const clicked = event.target;
    clicked.classList.add('active');
}