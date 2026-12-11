let timer;
export function showToast(message, type = "success") {
  const toast = document.querySelector("#toast");
  toast.textContent = message;
  toast.className = `toast show ${type}`;
  clearTimeout(timer);
  timer = setTimeout(() => { toast.className = "toast"; }, 4200);
}
