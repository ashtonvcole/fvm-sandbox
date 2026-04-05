import { Logger } from "./utils/logger.js";

/**
 * Find and set up WebGPU in the user's browser, if available.
 * @returns The device, context, canvas, and presentationFormat.
 */
async function initWebGPU() {
    Logger.info("Requesting WebGPU adapter...");
    
    // Check if the browser suppors WebGPU
    if (!navigator.gpu) {
        Logger.error("WebGPU is not supported in this browser.");
        return null;
    }
    
    // Request a GPU adapter
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
        Logger.error("Failed to find a compatible WebGPU adapter.");
        return null;
    }
    
    // Request a logical device
    const device = await adapter.requestDevice();
    Logger.info("WebGPU Device initialized successfully.")
    
    // Configure the canvas
    const canvas = document.getElementById("sim-canvas");
    const context = canvas.getContext("webgpu");
    
    // Get the optimal texture format for the display
    const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
        device: device,
        format: presentationFormat,
        alphaMode: "premultiplied",
    });
    Logger.info(`Canvas configured with format: ${presentationFormat}`);
    
    return {device, context, canvas, presentationFormat};
}

/**
 * Start the simulator.
 */
async function main() {
    Logger.info("Welcome to FVM Sandbox, version 0.1!");
    
    // Configure UI Elements
    const btnPlay = document.getElementById("btn-play");
    const btnStep = document.getElementById("btn-step");
    const btnReset = document.getElementById("btn-reset");
    
    // Initialize WebGPU
    const gpuState = await initWebGPU();
    if (!gpuState) {
        Logger.error("gpuState not found.");
        return;
    }
    
    // TODO: Initialize simulation state
    Logger.warn("Simulation not connected.");
    
    // Mock UI event listeners
    btnPlay.addEventListener("click", () => Logger.info("Play/pause button clicked"));
    btnStep.addEventListener("click", () => Logger.info("Step button clicked"));
    btnReset.addEventListener("click", () => Logger.info("Reset button clicked"));
}

main();