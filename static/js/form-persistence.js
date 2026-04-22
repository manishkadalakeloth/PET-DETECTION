/**
 * Form Data Persistence - Shared across all pages
 * Uses sessionStorage for tab-specific persistence (clears when tab closes)
 */

(function() {
    'use strict';

    // Storage key for shared form data (using sessionStorage for tab-specific persistence)
    const STORAGE_KEY = 'raceDetectionFormData';

    /**
     * Get all form data from the page
     */
    function getFormData() {
        const data = {};
        
        // Get all input, select, and textarea elements
        const inputs = document.querySelectorAll('input, select, textarea');
        
        inputs.forEach(input => {
            if (!input.id) return; // Skip elements without ID
            
            const id = input.id;
            
            if (input.type === 'checkbox') {
                data[id] = input.checked;
            } else if (input.type === 'radio') {
                if (input.checked) {
                    data[id] = input.value;
                }
            } else if (input.tagName === 'SELECT' && input.multiple) {
                // Multi-select
                const selected = Array.from(input.selectedOptions).map(opt => opt.value);
                data[id] = selected;
            } else {
                data[id] = input.value;
            }
        });
        
        return data;
    }

    /**
     * Save form data to sessionStorage
     */
    function saveFormData() {
        try {
            const currentData = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '{}');
            const newData = getFormData();
            
            // Merge with existing data
            const mergedData = { ...currentData, ...newData };
            
            sessionStorage.setItem(STORAGE_KEY, JSON.stringify(mergedData));
            console.log('Form data saved to sessionStorage');
        } catch (error) {
            console.error('Error saving form data:', error);
        }
    }

    /**
     * Restore form data from sessionStorage
     */
    function restoreFormData() {
        try {
            const savedData = sessionStorage.getItem(STORAGE_KEY);
            if (!savedData) return;
            
            const data = JSON.parse(savedData);
            
            Object.keys(data).forEach(id => {
                const element = document.getElementById(id);
                if (!element) return;
                
                const value = data[id];
                
                if (element.type === 'checkbox') {
                    element.checked = value === true;
                } else if (element.type === 'radio') {
                    if (element.value === value) {
                        element.checked = true;
                    }
                } else if (element.tagName === 'SELECT' && element.multiple) {
                    // Multi-select
                    if (Array.isArray(value)) {
                        Array.from(element.options).forEach(option => {
                            option.selected = value.includes(option.value);
                        });
                    }
                } else {
                    element.value = value || '';
                }
            });
            
            console.log('Form data restored from sessionStorage');
        } catch (error) {
            console.error('Error restoring form data:', error);
        }
    }

    /**
     * Setup auto-save on form changes
     */
    function setupAutoSave() {
        // Save on any input change
        document.addEventListener('change', saveFormData);
        document.addEventListener('input', saveFormData);
        
        console.log('Auto-save enabled for form fields (sessionStorage)');
    }

    /**
     * Clear saved form data
     */
    function clearFormData() {
        sessionStorage.removeItem(STORAGE_KEY);
        console.log('Form data cleared from sessionStorage');
    }

    /**
     * Initialize form persistence
     */
    function init() {
        // Restore data when page loads
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', function() {
                restoreFormData();
                setupAutoSave();
            });
        } else {
            restoreFormData();
            setupAutoSave();
        }
    }

    // Expose functions globally if needed
    window.FormPersistence = {
        save: saveFormData,
        restore: restoreFormData,
        clear: clearFormData
    };

    // Auto-initialize
    init();
})();
