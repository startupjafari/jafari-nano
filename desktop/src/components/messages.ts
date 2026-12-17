import { defineMessages } from '../shared/lib/i18n';

/** Shared domain components: async states, jobs, server paths, licenses. */
export const componentMessages = defineMessages({
  ru: {
    loading: 'Загрузка',
    code: 'код: {code}',
    retry: 'Повторить',
    needInApi: 'Нужно в API:',
    now: 'Сейчас:',
    cancelRequested: 'отмена запрошена',
    cancel: 'Отменить',
    jobProgress: 'Прогресс задачи',
  },
  en: {
    loading: 'Loading',
    code: 'code: {code}',
    retry: 'Retry',
    needInApi: 'Needed in the API:',
    now: 'Now:',
    cancelRequested: 'cancellation requested',
    cancel: 'Cancel',
    jobProgress: 'Job progress',
  },
  kk: {
    loading: 'Жүктелуде',
    code: 'код: {code}',
    retry: 'Қайталау',
    needInApi: 'API-де қажет:',
    now: 'Қазір:',
    cancelRequested: 'тоқтату сұралды',
    cancel: 'Тоқтату',
    jobProgress: 'Тапсырма барысы',
  },
});
