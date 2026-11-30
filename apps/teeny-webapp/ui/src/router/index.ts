import { createRouter, createWebHistory } from 'vue-router'

import ChatView from '@/views/ChatView.vue'
import ConsoleView from '@/views/ConsoleView.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  // A new top-level route also goes in APP_ROUTES (src/lib.rs), so the server serves the
  // page on it; any other path is a 404 there.
  routes: [
    { path: '/', redirect: '/chat' },
    { path: '/chat', component: ChatView },
    { path: '/console', component: ConsoleView },
    { path: '/:rest(.*)*', redirect: '/chat' },
  ],
})

export default router
