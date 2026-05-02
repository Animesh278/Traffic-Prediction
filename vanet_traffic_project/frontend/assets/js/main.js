/**
 * VANET Traffic — Main JS utilities
 * Shared UI logic, navigation, and helper functions
 */

// Navigation toggle
document.addEventListener('DOMContentLoaded', () => {
    const toggle = document.querySelector('.nav-toggle');
    const links = document.querySelector('.nav-links');
    if (toggle && links) {
        toggle.addEventListener('click', () => links.classList.toggle('open'));
    }

    // Collapsible sections
    document.querySelectorAll('.collapsible-header').forEach(header => {
        header.addEventListener('click', () => {
            header.parentElement.classList.toggle('open');
        });
    });

    // Tabs
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const tabGroup = btn.closest('.tabs-container');
            if (!tabGroup) return;
            tabGroup.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            tabGroup.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            btn.classList.add('active');
            const target = document.getElementById(btn.dataset.tab);
            if (target) target.classList.add('active');
        });
    });
});

// Utility functions
const Utils = {
    formatNumber(n) {
        if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
        if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
        return n.toLocaleString();
    },

    formatPercent(v) {
        return (v * 100).toFixed(2) + '%';
    },

    getBadgeClass(label) {
        const map = {
            'Free-flow': 'badge-freeflow',
            'Moderate': 'badge-moderate',
            'Heavy': 'badge-heavy',
            'Gridlock': 'badge-gridlock'
        };
        return map[label] || 'badge-freeflow';
    },

    getLabelIcon(label) {
        const map = {
            'Free-flow': '🟢',
            'Moderate': '🟡',
            'Heavy': '🟠',
            'Gridlock': '🔴'
        };
        return map[label] || '⚪';
    },

    showLoading() {
        const overlay = document.querySelector('.loading-overlay');
        if (overlay) overlay.classList.add('active');
    },

    hideLoading() {
        const overlay = document.querySelector('.loading-overlay');
        if (overlay) overlay.classList.remove('active');
    },

    showToast(message, type = 'info') {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.style.cssText = `
            position: fixed; bottom: 24px; right: 24px; padding: 14px 24px;
            background: ${type === 'error' ? '#ef4444' : type === 'success' ? '#10b981' : '#6366f1'};
            color: white; border-radius: 10px; font-size: 0.9rem; font-weight: 500;
            z-index: 300; box-shadow: 0 8px 24px rgba(0,0,0,0.4);
            animation: fadeIn 0.3s ease; cursor: pointer;
        `;
        toast.textContent = message;
        toast.onclick = () => toast.remove();
        document.body.appendChild(toast);
        setTimeout(() => toast.remove(), 4000);
    }
};
