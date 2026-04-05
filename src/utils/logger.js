export const Logger = {
    container: document.getElementById("log-container"),
    
    /**
     * General logging function. This writes to the page and console.
     * @param {string} message - The message to log.
     * @param {string} type - The kind of message: info, warn, or error.
     */
    log(message, type = "info") {
        // Define a span containing the message
        const span = document.createElement("span");
        span.className = `log-${type}`;
        const time = new Date().toLocaleTimeString();
        span.textContent = `[${time}] ${message}`;
        const br = document.createElement('br');
        
        // Add the span to the logger
        this.container.appendChild(span);
        this.container.appendChild(br);
        this.container.scrollTop = this.container.scrollHeight; // Auto-scroll to bottom
        
        // Send the message to the browser console, as well
        if (type === "error") console.error(message);
        else if (type === "warn") console.warn(message);
        else console.log(message);
    },
    
    // Shortcuts for each kind of message
    
    info(message) {
        this.log(message, "info");
    },
    
    warn(message) {
        this.log(message, "warn");
    },
    
    error(message) {
        this.log(message, "error");
    },
};