/**
 * Shared Theme Manager - Light/Dark Mode Persistence
 * Include this file in all pages for consistent theming
 */

// Initialize theme on page load
document.addEventListener('DOMContentLoaded', () => {
    loadTheme();
});

/**
 * Toggle between light and dark theme
 * Saves preference to localStorage
 */
function toggleTheme() {
    const body = document.body;
    const isLight = body.classList.toggle('light-theme');
    localStorage.setItem('theme', isLight ? 'light' : 'dark');
    updateThemeIcon(isLight);
    
    // Dispatch custom event for other scripts
    window.dispatchEvent(new CustomEvent('themeChanged', { detail: { isLight: isLight } }));
}

/**
 * Load saved theme from localStorage
 * Called automatically on page load
 */
function loadTheme() {
    const savedTheme = localStorage.getItem('theme');
    const body = document.body;
    
    if (savedTheme === 'light') {
        body.classList.add('light-theme');
        updateThemeIcon(true);
    } else {
        body.classList.remove('light-theme');
        updateThemeIcon(false);
    }
}

/**
 * Update theme toggle button icon and text
 * @param {boolean} isLight - True if light theme is active
 */
function updateThemeIcon(isLight) {
    const themeIcon = document.getElementById('themeIcon')
                   || document.querySelector('.theme-toggle i, .theme-btn i, .theme-toggle-btn i, [data-theme-icon]');
    const themeText = document.getElementById('themeText')
                   || document.querySelector('.theme-toggle span, .theme-btn span, .theme-toggle-btn span');
    
    if (themeIcon) {
        // Show icon for the mode you can switch TO
        themeIcon.className = isLight ? 'fas fa-moon' : 'fas fa-sun';
    }
    
    if (themeText) {
        // Show text for the mode you can switch TO (compact labels for pill button)
        themeText.textContent = isLight ? 'DARK' : 'LIGHT';
    }
}

/**
 * Check if light theme is currently active
 * @returns {boolean} True if light theme is active
 */
function isLightTheme() {
    return document.body.classList.contains('light-theme');
}

/**
 * Set theme programmatically
 * @param {string} theme - 'light' or 'dark'
 */
function setTheme(theme) {
    const body = document.body;
    const isLight = theme === 'light';
    
    if (isLight) {
        body.classList.add('light-theme');
    } else {
        body.classList.remove('light-theme');
    }
    
    localStorage.setItem('theme', theme);
    updateThemeIcon(isLight);
}

/**
 * Get current theme from localStorage
 * @returns {string} 'light' or 'dark'
 */
function getSavedTheme() {
    return localStorage.getItem('theme') || 'dark';
}
