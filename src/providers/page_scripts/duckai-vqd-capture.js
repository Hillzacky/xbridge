
    new Promise((resolve) => {
        let attempts = 0;
        const timer = setInterval(() => {
            attempts++;
            const btns = Array.from(document.querySelectorAll('button'));
            const startBtn = btns.find(b => /start|accept|agree|continue/i.test(b.textContent || ''));
            if (startBtn) {
                startBtn.click();
            }

            const ta = document.querySelector('textarea');
            if (ta) {
                clearInterval(timer);
                const nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
                nativeSetter.call(ta, 'hi');
                ta.dispatchEvent(new Event('input', { bubbles: true }));

                setTimeout(() => {
                    const form = ta.closest('form');
                    const submit = form ? form.querySelector('button[type="submit"]') : null;
                    if (submit && !submit.disabled) {
                        submit.click();
                    } else {
                        ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
                    }
                    resolve('submitted');
                }, 500);
                return;
            }

            if (attempts >= 40) {
                clearInterval(timer);
                resolve('no_textarea_found: ' + document.body.innerText.slice(0, 120));
            }
        }, 500);
    })
    