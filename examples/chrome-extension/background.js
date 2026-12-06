// The extension's service worker only opens the app page: the runtime needs a page (a worker of its own, WebGPU, and
// the origin-private file system for saved models), which an extension service worker can't give it.
chrome.action.onClicked.addListener(() => chrome.tabs.create({ url: chrome.runtime.getURL('app.html') }));
